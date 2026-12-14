#define IN_boundary
#include "boundary_private.h"
#include <mpi.h>

// FIXME: ARCHITECTURAL FLAW!  CUSTOM BCS AND SHARED FACES CANNOT
// COEXIST ON THE SAME FACE!  THIS MEANS THAT CUSTOM BOUNDARYS MUST
// REINJECT ALL ABSORBED PARTICLES IN THE SAME DOMAIN!

/**
 * Device-resident particle boundary processing.
 *
 * One call is one communication round.  Its input is the species' list of
 * in-flight particles on the device: sp->nm entries of sp->k_pc_d /
 * sp->k_pc_i_d (particle copies, with i = 8*voxel + face of the face hit) and
 * sp->k_pm_d (remaining displacement).  advance_p fills these for round 0, and
 * each round refills them with particles that need another round.
 * sp->k_pm_i_d (the holes left in the particle array) is never touched; the
 * compressor needs it after the last round.
 *
 * Each round:
 *   1. Pack kernel (per species): absorb (bound charge deposited atomically
 *      into rhob), or pack into the send buffer of the face hit.
 *   2. Exchange per-face counts, then the packed injectors, with MPI.  Device
 *      buffers are handed to MPI directly if the host can access them (host
 *      builds) or with VPIC_ENABLE_GPU_AWARE_MPI; otherwise they are staged
 *      through pinned host buffers.
 *   3. Unpack kernel (per species): finish each received particle's move with
 *      move_p_kokkos_local, depositing current atomically into jf.  Particles
 *      that come to rest are appended to sp->k_pr_d (sp->num_to_copy of them,
 *      appended to the particle array by copy_inbound_to_device); particles
 *      that hit another non-local boundary become the next round's input.
 *
 * The same code runs as GPU kernels in device builds and threaded on the host
 * (e.g. OpenMP) in host builds.  Particle order in the outputs, and the order
 * of the atomic jf/rhob sums, are nondeterministic.
 *
 * Custom particle boundary handlers (pbc_list) are not supported, as in the
 * previous host implementation.
 */

namespace {

enum { MAX_SP = 32 };

// Local mp port associated with a local face
constexpr int f2b[6] = { BOUNDARY(-1, 0, 0),
                         BOUNDARY( 0,-1, 0),
                         BOUNDARY( 0, 0,-1),
                         BOUNDARY( 1, 0, 0),
                         BOUNDARY( 0, 1, 0),
                         BOUNDARY( 0, 0, 1) };

// MPI tags.  A message sent across local face f carries tag base+f, so the
// receiver expects base + (its face + 3) % 6.  This disambiguates the two
// messages when both faces along an axis join the same rank.
constexpr int TAG_COUNT = 0x7a00;
constexpr int TAG_DATA  = 0x7a10;

// Layout of the device counter block
enum : int {
  C_SEND     = 0,              // [6]      injectors packed per face
  C_REQUEUE  = 6,              // [MAX_SP] particles queued for the next round
  C_LANDED   = 6 + MAX_SP,     // [MAX_SP] particles that came to rest
  C_ABSORBED = 6 + 2*MAX_SP,   // [MAX_SP] absorbed particles (pb_diag only)
  C_DROPPED  = 6 + 3*MAX_SP,   // unknown boundary interaction
  C_OVERFLOW,                  // lost to a full buffer
  C_COUNT
};

using injector_view_t   = Kokkos::View<particle_injector_t*>;
using injector_mirror_t = Kokkos::View<particle_injector_t*, Kokkos::SharedHostPinnedSpace>;
using counter_view_t    = Kokkos::View<int*>;

// The field array with atomic updates, for the jf and rhob deposits
using field_atomic_t = Kokkos::View<k_field_t::data_type,
                                    k_field_t::array_layout,
                                    k_field_t::device_type,
                                    Kokkos::MemoryTraits<Kokkos::Atomic> >;

#ifdef VPIC_ENABLE_GPU_AWARE_MPI
constexpr bool mpi_on_device_buffers = true;
#else
constexpr bool mpi_on_device_buffers =
  Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                             injector_view_t::memory_space>::accessible;
#endif

// Persistent, grow-only work buffers.  Created on first use and released
// before Kokkos::finalize.
struct buffers_t {
  injector_view_t   send[6];
  injector_mirror_t send_h[6];
  injector_view_t   recv;
  injector_mirror_t recv_h;
  counter_view_t                  counters;
  counter_view_t::host_mirror_type      counters_h;
  Kokkos::View<int*>              absorbed;  // Indices of absorbed particles
  k_particle_copy_t               pbd_p;     // Gathered absorbed particles
  k_particle_i_copy_t             pbd_i;
  k_particle_copy_t::host_mirror_type   pbd_p_h;
  k_particle_i_copy_t::host_mirror_type pbd_i_h;
};

buffers_t* buffers = nullptr;

buffers_t&
get_buffers() {
  if( !buffers ) {
    buffers = new buffers_t;
    buffers->counters   = counter_view_t( "boundary_p counters", C_COUNT );
    buffers->counters_h = Kokkos::create_mirror_view( buffers->counters );
    Kokkos::push_finalize_hook( []() { delete buffers; buffers = nullptr; } );
  }
  return *buffers;
}

// Grow v to hold at least n entries (contents are not preserved)
template<class view_t>
void
grow( view_t& v, size_t n, const char* label ) {
  if( v.extent(0) >= n ) return;
  const size_t cap = n + n/2 + 16;
  v = view_t( Kokkos::view_alloc( Kokkos::WithoutInitializing, std::string(label) ), cap );
}

// Send absorbed particles of one species to its particle boundary diagnostic
void
write_pb_diagnostic( buffers_t& b, species_t* sp, const int base, const int n ) {
  if( n<=0 ) return;
  grow( b.pbd_p, n, "boundary_p pbd particles" );
  grow( b.pbd_i, n, "boundary_p pbd voxels" );
  const auto& pc   = sp->k_pc_d;
  const auto& pci  = sp->k_pc_i_d;
  const auto& idx  = b.absorbed;
  const auto& out  = b.pbd_p;
  const auto& outi = b.pbd_i;
  Kokkos::parallel_for( "boundary_p gather absorbed",
    Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const int k ) {
      const int m = idx( base+k );
      for( int c=0; c<PARTICLE_VAR_COUNT; c++ ) out( k, c ) = pc( m, c );
      outi( k ) = pci( m );   // Already decoded to the voxel by the pack kernel
    });
  if( b.pbd_p_h.extent(0) < b.pbd_p.extent(0) ) {
    b.pbd_p_h = Kokkos::create_mirror_view( b.pbd_p );
    b.pbd_i_h = Kokkos::create_mirror_view( b.pbd_i );
  }
  Kokkos::deep_copy( Kokkos::subview( b.pbd_p_h, std::make_pair(0,n), Kokkos::ALL ),
                     Kokkos::subview( b.pbd_p,   std::make_pair(0,n), Kokkos::ALL ) );
  Kokkos::deep_copy( Kokkos::subview( b.pbd_i_h, std::make_pair(0,n) ),
                     Kokkos::subview( b.pbd_i,   std::make_pair(0,n) ) );
  for( int k=0; k<n; k++ ) pbd_write_to_buffer( sp, b.pbd_p_h, b.pbd_i_h, k );
}

} // namespace

void
boundary_p_kokkos(
        particle_bc_t       * RESTRICT pbc_list,
        species_t           * RESTRICT sp_list,
        field_array_t       * RESTRICT fa
      )
{
  if( !sp_list ) return; // Nothing to do if no species
  if( !fa ) ERROR(( "Bad args" ));

  const int nsp = num_species( sp_list );
  if( nsp > MAX_SP ) ERROR(( "Update this to support more species" ));

  buffers_t& b = get_buffers();
  grid_t* g = fa->g;

  const int64_t rangel = g->rangel;
  const int64_t rangeh = g->rangeh;
  const int64_t rangem = g->range[world_size];
  const int nx = g->nx, ny = g->ny, nz = g->nz;
  const int sy = g->sy, sz = g->sz;
  const float r8V = g->r8V;
  const float cx = 0.25 * g->rdy * g->rdz / g->dt;
  const float cy = 0.25 * g->rdz * g->rdx / g->dt;
  const float cz = 0.25 * g->rdx * g->rdy / g->dt;

  int bc[6], shared[6];
  Kokkos::Array<int64_t,6> range;
  for( int face=0; face<6; face++ ) {
    bc[face] = g->bc[f2b[face]];
    shared[face] = (bc[face]>=0) && (bc[face]<world_size) &&
                   (bc[face]!=world_rank);
    range[face] = shared[face] ? g->range[bc[face]] : 0;
  }

  species_t* sp;
  species_t* sp_by_id[MAX_SP];
  size_t nm_total = 0;
  LIST_FOR_EACH( sp, sp_list ) {
    sp_by_id[sp->id] = sp;
    nm_total += sp->nm;
  }

  // Size the send buffers for the worst case (every particle to one face)
  for( int face=0; face<6; face++ ) if( shared[face] ) {
    grow( b.send[face], nm_total, "boundary_p send" );
    if( !mpi_on_device_buffers && b.send_h[face].extent(0) < b.send[face].extent(0) )
      b.send_h[face] = injector_mirror_t( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                          std::string("boundary_p send staging") ),
                                          b.send[face].extent(0) );
  }
  grow( b.absorbed, nm_total, "boundary_p absorbed" );

  // Reset the counters; particles that came to rest accumulate over rounds
  for( int c=0; c<C_COUNT; c++ ) b.counters_h(c) = 0;
  LIST_FOR_EACH( sp, sp_list ) b.counters_h( C_LANDED + sp->id ) = sp->num_to_copy;
  Kokkos::deep_copy( b.counters, b.counters_h );

  // Begin receiving the per-face counts
  int n_send[6] = {0}, n_recv[6] = {0};
  MPI_Request count_recv[6], count_send[6], data_recv[6], data_send[6];
  for( int face=0; face<6; face++ ) {
    count_recv[face] = count_send[face] = MPI_REQUEST_NULL;
    data_recv[face]  = data_send[face]  = MPI_REQUEST_NULL;
    if( shared[face] )
      MPI_Irecv( &n_recv[face], 1, MPI_INT, bc[face], TAG_COUNT + (face+3)%6,
                 MPI_COMM_WORLD, &count_recv[face] );
  }

  //--------------------------------------------------------------------------
  // Pack: absorb, or load the send buffer of the face hit
  //--------------------------------------------------------------------------

  const field_atomic_t f_atomic = fa->k_f_d;
  const auto& neighbor = g->k_neighbor_d;
  const auto& counters = b.counters;
  const auto& absorbed = b.absorbed;
  Kokkos::Array<injector_view_t,6> send;
  for( int face=0; face<6; face++ ) send[face] = b.send[face];

  int pbd_base[MAX_SP];
  int base = 0;
  LIST_FOR_EACH( sp, sp_list ) {
    const int n = sp->nm;
    pbd_base[sp->id] = base;
    if( n==0 ) continue;

    const auto& pc  = sp->k_pc_d;
    const auto& pci = sp->k_pc_i_d;
    const auto& pm  = sp->k_pm_d;
    const int32_t sp_id = sp->id;
    const float qr8V = sp->q * r8V;
    const bool pbd = sp->pb_diag && sp->pb_diag->enable;
    const int my_base = base;

    Kokkos::parallel_for( "boundary_p pack",
      Kokkos::RangePolicy<>( 0, n ), KOKKOS_LAMBDA( const int m ) {
        int voxel = pci(m);
        const int face = voxel & 7;
        voxel >>= 3;
        pci(m) = voxel;
        const int64_t nn = neighbor( 6*voxel + face );

        if( nn==absorb_particles ) {
          float w[8];
          rhob_weights( pc(m, particle_var::dx), pc(m, particle_var::dy),
                        pc(m, particle_var::dz), pc(m, particle_var::w),
                        voxel, qr8V, nx, ny, nz, sy, sz, w );
          f_atomic( voxel,         field_var::rhob ) += w[0];
          f_atomic( voxel+1,       field_var::rhob ) += w[1];
          f_atomic( voxel+sy,      field_var::rhob ) += w[2];
          f_atomic( voxel+sy+1,    field_var::rhob ) += w[3];
          f_atomic( voxel+sz,      field_var::rhob ) += w[4];
          f_atomic( voxel+sz+1,    field_var::rhob ) += w[5];
          f_atomic( voxel+sz+sy,   field_var::rhob ) += w[6];
          f_atomic( voxel+sz+sy+1, field_var::rhob ) += w[7];
          if( pbd ) {
            const int k = Kokkos::atomic_fetch_add( &counters( C_ABSORBED + sp_id ), 1 );
            absorbed( my_base + k ) = m;
          }
        }
        else if( ((nn>=0) & (nn< rangel)) | ((nn>rangeh) & (nn<=rangem)) ) {
          const int k = Kokkos::atomic_fetch_add( &counters( C_SEND + face ), 1 );
          particle_injector_t& pi = send[face]( k );
          pi.dx = pc(m, particle_var::dx);
          pi.dy = pc(m, particle_var::dy);
          pi.dz = pc(m, particle_var::dz);
          pi.ux = pc(m, particle_var::ux);
          pi.uy = pc(m, particle_var::uy);
          pi.uz = pc(m, particle_var::uz);
          pi.w  = pc(m, particle_var::w);
          pi.dispx = pm(m, particle_mover_var::dispx);
          pi.dispy = pm(m, particle_mover_var::dispy);
          pi.dispz = pm(m, particle_mover_var::dispz);
          // Put the particle on the receiver's side of the shared face
          (&pi.dx)[ face%3 ] = (face<3) ? 1.f : -1.f;
          pi.i     = nn - range[face];
          pi.sp_id = sp_id;
        }
        else {
          // Custom boundary handlers are not supported
          Kokkos::atomic_add( &counters( C_DROPPED ), 1 );
        }
      });
    base += n;
  }

  Kokkos::deep_copy( b.counters_h, b.counters ); // Also fences the packs
  for( int face=0; face<6; face++ ) n_send[face] = b.counters_h( C_SEND + face );
  if( b.counters_h( C_DROPPED ) )
    WARNING(( "Unknown boundary interaction ... dropped %d particles",
              b.counters_h( C_DROPPED ) ));
  LIST_FOR_EACH( sp, sp_list ) {
    if( sp->pb_diag && sp->pb_diag->enable )
      write_pb_diagnostic( b, sp, pbd_base[sp->id],
                           b.counters_h( C_ABSORBED + sp->id ) );
    sp->nm = 0;
  }

  //--------------------------------------------------------------------------
  // Exchange counts, then injectors
  //--------------------------------------------------------------------------

  for( int face=0; face<6; face++ ) if( shared[face] )
    MPI_Isend( &n_send[face], 1, MPI_INT, bc[face], TAG_COUNT + face,
               MPI_COMM_WORLD, &count_send[face] );
  MPI_Waitall( 6, count_recv, MPI_STATUSES_IGNORE );

  int recv_off[7];
  recv_off[0] = 0;
  for( int face=0; face<6; face++ ) recv_off[face+1] = recv_off[face] + n_recv[face];
  const int n_recv_total = recv_off[6];
  grow( b.recv, n_recv_total, "boundary_p recv" );
  if( !mpi_on_device_buffers && b.recv_h.extent(0) < b.recv.extent(0) )
    b.recv_h = injector_mirror_t( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                  std::string("boundary_p recv staging") ),
                                  b.recv.extent(0) );
  particle_injector_t* recv_buf = mpi_on_device_buffers ? b.recv.data() : b.recv_h.data();

  const int isz = sizeof(particle_injector_t);
  for( int face=0; face<6; face++ ) if( shared[face] && n_recv[face] )
    MPI_Irecv( recv_buf + recv_off[face], n_recv[face]*isz, MPI_BYTE, bc[face],
               TAG_DATA + (face+3)%6, MPI_COMM_WORLD, &data_recv[face] );

  for( int face=0; face<6; face++ ) if( shared[face] && n_send[face] ) {
    particle_injector_t* send_buf = b.send[face].data();
    if( !mpi_on_device_buffers ) {
      Kokkos::deep_copy( Kokkos::subview( b.send_h[face], std::make_pair(0, n_send[face]) ),
                         Kokkos::subview( b.send[face],   std::make_pair(0, n_send[face]) ) );
      send_buf = b.send_h[face].data();
    }
    MPI_Isend( send_buf, n_send[face]*isz, MPI_BYTE, bc[face], TAG_DATA + face,
               MPI_COMM_WORLD, &data_send[face] );
  }

  MPI_Waitall( 6, data_recv, MPI_STATUSES_IGNORE );
  if( !mpi_on_device_buffers && n_recv_total )
    Kokkos::deep_copy( Kokkos::subview( b.recv,   std::make_pair(0, n_recv_total) ),
                       Kokkos::subview( b.recv_h, std::make_pair(0, n_recv_total) ) );

  //--------------------------------------------------------------------------
  // Unpack: finish each received particle's move
  //--------------------------------------------------------------------------

  if( n_recv_total ) {
    const auto& recv = b.recv;
    for( int id=0; id<nsp; id++ ) {
      sp = sp_by_id[id];
      const auto& pc  = sp->k_pc_d;    // Next round's input
      const auto& pci = sp->k_pc_i_d;
      const auto& pm  = sp->k_pm_d;
      const auto& pr  = sp->k_pr_d;    // Came to rest; appended later
      const auto& pri = sp->k_pr_i_d;
      const int cap_requeue = pc.extent(0);
      const int cap_landed  = pr.extent(0);
      const float q = sp->q;

      Kokkos::parallel_for( "boundary_p unpack",
        Kokkos::RangePolicy<>( 0, n_recv_total ), KOKKOS_LAMBDA( const int k ) {
          const particle_injector_t& pi = recv( k );
          if( pi.sp_id != id ) return;

          particle_t p = { pi.dx, pi.dy, pi.dz, pi.i, pi.ux, pi.uy, pi.uz, pi.w };
          particle_mover_t pmv;
          pmv.dispx = pi.dispx; pmv.dispy = pi.dispy; pmv.dispz = pi.dispz;
          pmv.i = 0; // Unused: the particle is held in p

          const int ret = move_p_kokkos_local<field_var::jfx, field_var::jfy, field_var::jfz>(
                  p, pmv, f_atomic, neighbor, rangel, rangeh,
                  nx, ny, nz, cx, cy, cz, q );

          if( ret ) {
            // Hit another non-local boundary: input for the next round
            const int j = Kokkos::atomic_fetch_add( &counters( C_REQUEUE + id ), 1 );
            if( j >= cap_requeue ) { Kokkos::atomic_add( &counters( C_OVERFLOW ), 1 ); return; }
            pc(j, particle_var::dx) = p.dx;
            pc(j, particle_var::dy) = p.dy;
            pc(j, particle_var::dz) = p.dz;
            pc(j, particle_var::ux) = p.ux;
            pc(j, particle_var::uy) = p.uy;
            pc(j, particle_var::uz) = p.uz;
            pc(j, particle_var::w)  = p.w;
            pci(j) = p.i;
            pm(j, particle_mover_var::dispx) = pmv.dispx;
            pm(j, particle_mover_var::dispy) = pmv.dispy;
            pm(j, particle_mover_var::dispz) = pmv.dispz;
          }
          else {
            const int j = Kokkos::atomic_fetch_add( &counters( C_LANDED + id ), 1 );
            if( j >= cap_landed ) { Kokkos::atomic_add( &counters( C_OVERFLOW ), 1 ); return; }
            pr(j, particle_var::dx) = p.dx;
            pr(j, particle_var::dy) = p.dy;
            pr(j, particle_var::dz) = p.dz;
            pr(j, particle_var::ux) = p.ux;
            pr(j, particle_var::uy) = p.uy;
            pr(j, particle_var::uz) = p.uz;
            pr(j, particle_var::w)  = p.w;
            pri(j) = p.i;
          }
        });
    }
  }

  MPI_Waitall( 6, count_send, MPI_STATUSES_IGNORE );
  MPI_Waitall( 6, data_send,  MPI_STATUSES_IGNORE );

  Kokkos::deep_copy( b.counters_h, b.counters ); // Also fences the unpacks
  if( b.counters_h( C_OVERFLOW ) )
    ERROR(( "boundary_p: %d received particles did not fit in the mover "
            "buffers; increase max_local_nm", b.counters_h( C_OVERFLOW ) ));
  LIST_FOR_EACH( sp, sp_list ) {
    sp->nm          = b.counters_h( C_REQUEUE + sp->id );
    sp->num_to_copy = b.counters_h( C_LANDED  + sp->id );
  }
}
