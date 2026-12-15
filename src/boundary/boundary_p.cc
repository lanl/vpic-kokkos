#define IN_boundary
#include "boundary_private.h"
#include <mpi.h>
#include <utility>

// FIXME: ARCHITECTURAL FLAW!  CUSTOM BCS AND SHARED FACES CANNOT
// COEXIST ON THE SAME FACE!  THIS MEANS THAT CUSTOM BOUNDARYS MUST
// REINJECT ALL ABSORBED PARTICLES IN THE SAME DOMAIN!

/**
 * Device-resident particle boundary processing.
 *
 * One call runs all num_comm_round communication rounds.  The input of round
 * 0 is what advance_p left on the device: sp->nm entries of sp->k_pc_d /
 * sp->k_pc_i_d (particle copies, with i = 8*voxel + face of the face hit) and
 * sp->k_pm_d (remaining displacement).  Each round refills these with the
 * particles that need another round.  sp->k_pm_i_d (the holes left in the
 * particle array) is never touched; the compressor needs it afterwards.
 *
 * Each round:
 *   1. Pack kernel (per species): absorb (bound charge deposited atomically
 *      into rhob), or pack into the send buffer of the face hit.
 *   2. Exchange the packed injectors with MPI: one message per shared face
 *      (possibly empty).  The receiver learns each message's size with a
 *      matched probe (MPI_Improbe / MPI_Imrecv), so no separate count
 *      exchange is needed.  Device buffers are handed to MPI directly if the
 *      host can access them (host builds) or with
 *      VPIC_ENABLE_GPU_AWARE_MPI_PARTICLES; otherwise they are staged through
 *      pinned host buffers.
 *   3. Unpack kernel, launched for each batch of faces as they arrive (all
 *      species in one kernel): finish each received particle's move with
 *      move_p_kokkos_local, depositing current atomically into jf.  Particles
 *      that come to rest are appended to sp->k_pr_d (sp->num_to_copy of them,
 *      appended to the particle array by copy_inbound_to_device); particles
 *      that hit another non-local boundary become the next round's input.
 *
 * Host-device synchronization is kept to what the protocol needs.  The
 * counters for all rounds live in one device block, cleared once.  The host
 * reads back only the per-face send counts after each nonempty pack (MPI needs
 * the message sizes) and the whole block once at the end.  A round's pack is
 * launched over an upper bound the host already knows (round 0: the mover
 * count; later rounds: the number of particles received in the previous
 * round) and reads the exact count on the device; when the bound is zero the
 * pack and its readback are skipped.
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

// MPI tag.  A message sent across local face f carries tag TAG_DATA+f, so the
// receiver expects TAG_DATA + (its face + 3) % 6.  This disambiguates the two
// messages when both faces along an axis join the same rank.  Messages with
// the same source and tag do not overtake, and each face is received exactly
// once per round, so a neighbor's early message for the next round waits.
constexpr int TAG_DATA = 0x7a10;

// Layout of the device counter block: one block per round, then globals
enum : int {
  R_SEND     = 0,              // [6]      injectors packed per face
  R_REQUEUE  = 6,              // [MAX_SP] particles queued for the next round
  R_ABSORBED = 6 + MAX_SP,     // [MAX_SP] absorbed particles (pb_diag only)
  ROUND_SIZE = 6 + 2*MAX_SP
};
enum : int {
  G_LANDED   = 0,              // [MAX_SP] particles that came to rest
  G_DROPPED  = MAX_SP,         // unknown boundary interaction or species
  G_OVERFLOW,                  // lost to a full buffer
  G_SIZE
};

using injector_view_t   = Kokkos::View<particle_injector_t*>;
using injector_mirror_t = Kokkos::View<particle_injector_t*, Kokkos::SharedHostPinnedSpace>;
using counter_view_t    = Kokkos::View<int*>;

constexpr bool device_is_host_accessible =
  Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                             injector_view_t::memory_space>::accessible;

// Host copy of the counters: the device view itself in host builds, pinned
// memory otherwise (small pageable copies cost ~10-20 us each)
using counter_mirror_t = decltype( Kokkos::create_mirror_view(
  Kokkos::SharedHostPinnedSpace(), std::declval<counter_view_t>() ) );

// The field array with atomic updates, for the jf and rhob deposits
using field_atomic_t = Kokkos::View<k_field_t::data_type,
                                    k_field_t::array_layout,
                                    k_field_t::device_type,
                                    Kokkos::MemoryTraits<Kokkos::Atomic> >;

#ifdef VPIC_ENABLE_GPU_AWARE_MPI_PARTICLES
constexpr bool mpi_on_device_buffers = true;
#else
constexpr bool mpi_on_device_buffers = device_is_host_accessible;
#endif

// Where the unpack kernel writes one species' particles: raw pointers and
// strides into the species' device views, so the table is plain data that can
// live in a device View and serve all species in one kernel.
struct sp_out_t {
  float* pc;  size_t pc_s0, pc_s1;    // k_pc_d:   next round's input
  int*   pci;                         // k_pc_i_d
  float* pm;  size_t pm_s0, pm_s1;    // k_pm_d:   next round's displacement
  float* pr;  size_t pr_s0, pr_s1;    // k_pr_d:   came to rest
  int*   pri;                         // k_pr_i_d
  int    cap_requeue, cap_landed;
  float  q;
};

sp_out_t
make_sp_out( const species_t* sp ) {
  sp_out_t t;
  t.pc  = sp->k_pc_d.data();   t.pc_s0 = sp->k_pc_d.stride(0); t.pc_s1 = sp->k_pc_d.stride(1);
  t.pci = sp->k_pc_i_d.data();
  t.pm  = sp->k_pm_d.data();   t.pm_s0 = sp->k_pm_d.stride(0); t.pm_s1 = sp->k_pm_d.stride(1);
  t.pr  = sp->k_pr_d.data();   t.pr_s0 = sp->k_pr_d.stride(0); t.pr_s1 = sp->k_pr_d.stride(1);
  t.pri = sp->k_pr_i_d.data();
  t.cap_requeue = sp->k_pc_d.extent(0) < sp->k_pm_d.extent(0) ?
                  sp->k_pc_d.extent(0) : sp->k_pm_d.extent(0);
  t.cap_landed  = sp->k_pr_d.extent(0);
  t.q = sp->q;
  return t;
}

bool
same_sp_out( const sp_out_t& a, const sp_out_t& b ) {
  return a.pc==b.pc && a.pc_s0==b.pc_s0 && a.pc_s1==b.pc_s1 && a.pci==b.pci &&
         a.pm==b.pm && a.pm_s0==b.pm_s0 && a.pm_s1==b.pm_s1 &&
         a.pr==b.pr && a.pr_s0==b.pr_s0 && a.pr_s1==b.pr_s1 && a.pri==b.pri &&
         a.cap_requeue==b.cap_requeue && a.cap_landed==b.cap_landed && a.q==b.q;
}

// Persistent, grow-only work buffers.  Created on first use and released
// before Kokkos::finalize.
struct buffers_t {
  injector_view_t   send[6];
  injector_mirror_t send_h[6];
  injector_view_t   recv[6];
  injector_mirror_t recv_h[6];
  counter_view_t    counters;
  counter_mirror_t  counters_h;
  Kokkos::View<sp_out_t*>                   sp_table;  // Indexed by species id
  Kokkos::View<sp_out_t*>::host_mirror_type sp_table_h;
  int sp_table_n = 0;
  Kokkos::View<int*>                    absorbed;  // Indices of absorbed particles
  k_particle_copy_t                     pbd_p;     // Gathered absorbed particles
  k_particle_i_copy_t                   pbd_i;
  k_particle_copy_t::host_mirror_type   pbd_p_h;
  k_particle_i_copy_t::host_mirror_type pbd_i_h;
};

buffers_t* buffers = nullptr;

buffers_t&
get_buffers() {
  if( !buffers ) {
    buffers = new buffers_t;
    buffers->sp_table   = Kokkos::View<sp_out_t*>( "boundary_p species table", MAX_SP );
    buffers->sp_table_h = Kokkos::create_mirror_view( buffers->sp_table );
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

// Copy counters [begin, end) to the host (fences the preceding kernels)
void
read_counters( buffers_t& b, const int begin, const int end ) {
  if( device_is_host_accessible ) { Kokkos::fence(); return; }
  const auto range = std::make_pair( begin, end );
  Kokkos::deep_copy( Kokkos::subview( b.counters_h, range ),
                     Kokkos::subview( b.counters,   range ) );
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
        field_array_t       * RESTRICT fa,
        const int                      num_comm_round
      )
{
  if( !sp_list || num_comm_round<1 ) return; // Nothing to do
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

  int bc[6], shared[6], n_shared = 0;
  Kokkos::Array<int64_t,6> range;
  for( int face=0; face<6; face++ ) {
    bc[face] = g->bc[f2b[face]];
    shared[face] = (bc[face]>=0) && (bc[face]<world_size) &&
                   (bc[face]!=world_rank);
    range[face] = shared[face] ? g->range[bc[face]] : 0;
    if( shared[face] ) n_shared++;
  }

  species_t* sp;
  species_t* sp_by_id[MAX_SP];
  bool any_pbd = false;
  LIST_FOR_EACH( sp, sp_list ) {
    sp_by_id[sp->id] = sp;
    if( sp->num_to_copy )
      ERROR(( "boundary_p: species %s has %zu received particles not yet appended",
              sp->name, sp->num_to_copy ));
    if( sp->pb_diag && sp->pb_diag->enable ) any_pbd = true;
  }

  // Where the unpack kernel writes each species (refreshed only if a species
  // buffer moved)
  {
    bool changed = ( b.sp_table_n != nsp );
    for( int id=0; id<nsp; id++ ) {
      const sp_out_t t = make_sp_out( sp_by_id[id] );
      if( !same_sp_out( t, b.sp_table_h(id) ) ) { b.sp_table_h(id) = t; changed = true; }
    }
    if( changed ) { Kokkos::deep_copy( b.sp_table, b.sp_table_h ); b.sp_table_n = nsp; }
  }

  // One counter block for all rounds, cleared on the device
  const int G0 = num_comm_round*ROUND_SIZE;     // Start of the globals
  const int n_counters = G0 + G_SIZE;
  if( (int)b.counters.extent(0) < n_counters ) {
    b.counters   = counter_view_t( "boundary_p counters", n_counters );
    b.counters_h = Kokkos::create_mirror_view( Kokkos::SharedHostPinnedSpace(), b.counters );
  }
  Kokkos::deep_copy( Kokkos::DefaultExecutionSpace(),
                     Kokkos::subview( b.counters, std::make_pair(0, n_counters) ), 0 );

  const field_atomic_t f_atomic = fa->k_f_d;
  const auto& neighbor = g->k_neighbor_d;
  const auto& counters = b.counters;
  const auto& table    = b.sp_table;
  const int isz = sizeof(particle_injector_t);

  // Upper bound on each species' input this round.  Round 0: exact.
  int bound[MAX_SP];
  LIST_FOR_EACH( sp, sp_list ) bound[sp->id] = sp->nm;

  for( int round=0; round<num_comm_round; round++ ) {
    const int R  = round*ROUND_SIZE;            // This round's counters
    const int Rp = (round-1)*ROUND_SIZE;        // Previous round's (round>0)

    //------------------------------------------------------------------------
    // Pack: absorb, or load the send buffer of the face hit
    //------------------------------------------------------------------------

    size_t bound_total = 0;
    for( int id=0; id<nsp; id++ ) bound_total += bound[id];

    int n_send[6] = {0,0,0,0,0,0};
    if( bound_total ) {
      for( int face=0; face<6; face++ ) if( shared[face] ) {
        grow( b.send[face], bound_total, "boundary_p send" );
        if( !mpi_on_device_buffers && b.send_h[face].extent(0) < b.send[face].extent(0) )
          b.send_h[face] = injector_mirror_t( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                              std::string("boundary_p send staging") ),
                                              b.send[face].extent(0) );
      }
      if( any_pbd ) grow( b.absorbed, bound_total, "boundary_p absorbed" );

      Kokkos::Array<injector_view_t,6> send;
      for( int face=0; face<6; face++ ) send[face] = b.send[face];
      const auto& absorbed = b.absorbed;

      int pbd_base[MAX_SP];
      int base = 0;
      for( int id=0; id<nsp; id++ ) {
        sp = sp_by_id[id];
        const int n_bound = bound[id];
        pbd_base[id] = base;
        base += n_bound;
        if( n_bound==0 ) continue;

        const auto& pc  = sp->k_pc_d;
        const auto& pci = sp->k_pc_i_d;
        const auto& pm  = sp->k_pm_d;
        const float qr8V = sp->q * r8V;
        const bool pbd = sp->pb_diag && sp->pb_diag->enable;
        const int my_base = pbd_base[id];
        const int n_exact = (round==0) ? n_bound : -1;   // -1: read on device
        const int c_in    = Rp + R_REQUEUE + id;

        Kokkos::parallel_for( "boundary_p pack",
          Kokkos::RangePolicy<>( 0, n_bound ), KOKKOS_LAMBDA( const int m ) {
            const int n_in = ( n_exact>=0 ) ? n_exact : counters( c_in );
            if( m >= n_in ) return;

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
                const int k = Kokkos::atomic_fetch_add( &counters( R + R_ABSORBED + id ), 1 );
                absorbed( my_base + k ) = m;
              }
            }
            else if( ((nn>=0) & (nn< rangel)) | ((nn>rangeh) & (nn<=rangem)) ) {
              const int k = Kokkos::atomic_fetch_add( &counters( R + R_SEND + face ), 1 );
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
              pi.sp_id = id;
            }
            else {
              // Custom boundary handlers are not supported
              Kokkos::atomic_add( &counters( G0 + G_DROPPED ), 1 );
            }
          });
      }

      // MPI needs the message sizes
      read_counters( b, R, R + ROUND_SIZE );
      for( int face=0; face<6; face++ ) n_send[face] = b.counters_h( R + R_SEND + face );
      if( any_pbd ) LIST_FOR_EACH( sp, sp_list )
        if( sp->pb_diag && sp->pb_diag->enable )
          write_pb_diagnostic( b, sp, pbd_base[sp->id],
                               b.counters_h( R + R_ABSORBED + sp->id ) );
    }

    //------------------------------------------------------------------------
    // Exchange: one message per shared face, sized by probing on receipt.
    // Unpack the faces in batches as they arrive.
    //------------------------------------------------------------------------

    MPI_Request data_send[6], data_recv[6];
    for( int face=0; face<6; face++ ) data_send[face] = data_recv[face] = MPI_REQUEST_NULL;

    for( int face=0; face<6; face++ ) if( shared[face] ) {
      particle_injector_t* send_buf = b.send[face].data();
      if( !mpi_on_device_buffers ) {
        if( n_send[face] )
          Kokkos::deep_copy( Kokkos::subview( b.send_h[face], std::make_pair(0, n_send[face]) ),
                             Kokkos::subview( b.send[face],   std::make_pair(0, n_send[face]) ) );
        send_buf = b.send_h[face].data();
      }
      MPI_Isend( send_buf, n_send[face]*isz, MPI_BYTE, bc[face], TAG_DATA + face,
                 MPI_COMM_WORLD, &data_send[face] );
    }

    int  n_recv[6] = {0,0,0,0,0,0};
    bool posted[6] = {false,false,false,false,false,false};
    int  pending = n_shared;    // Shared faces not yet received
    int  n_recv_total = 0;

    while( pending ) {

      // Post a receive for each face whose message has arrived
      for( int face=0; face<6; face++ ) if( shared[face] && !posted[face] ) {
        int flag = 0;
        MPI_Message msg;
        MPI_Status  status;
        MPI_Improbe( bc[face], TAG_DATA + (face+3)%6, MPI_COMM_WORLD, &flag, &msg, &status );
        if( !flag ) continue;
        int bytes = 0;
        MPI_Get_count( &status, MPI_BYTE, &bytes );
        if( bytes % isz ) ERROR(( "boundary_p: received a truncated particle message" ));
        n_recv[face] = bytes / isz;
        n_recv_total += n_recv[face];
        grow( b.recv[face], n_recv[face], "boundary_p recv" );
        if( !mpi_on_device_buffers && b.recv_h[face].extent(0) < b.recv[face].extent(0) )
          b.recv_h[face] = injector_mirror_t( Kokkos::view_alloc( Kokkos::WithoutInitializing,
                                              std::string("boundary_p recv staging") ),
                                              b.recv[face].extent(0) );
        void* recv_buf = mpi_on_device_buffers ? (void*)b.recv[face].data()
                                               : (void*)b.recv_h[face].data();
        MPI_Imrecv( recv_buf, bytes, MPI_BYTE, &msg, &data_recv[face] );
        posted[face] = true;
      }

      // Unpack whatever has been received, all species and faces in one kernel
      int n_ready = 0, ready[6];
      MPI_Testsome( 6, data_recv, &n_ready, ready, MPI_STATUSES_IGNORE );
      if( n_ready==MPI_UNDEFINED || n_ready==0 ) continue;
      pending -= n_ready;

      bool in_batch[6] = {false,false,false,false,false,false};
      for( int r=0; r<n_ready; r++ ) in_batch[ ready[r] ] = true;
      Kokkos::Array<int,7> off;
      Kokkos::Array<injector_view_t,6> recv;
      off[0] = 0;
      for( int face=0; face<6; face++ ) {
        const int n = in_batch[face] ? n_recv[face] : 0;
        off[face+1] = off[face] + n;
        recv[face] = b.recv[face];
        if( n && !mpi_on_device_buffers )
          Kokkos::deep_copy( Kokkos::subview( b.recv[face],   std::make_pair(0, n) ),
                             Kokkos::subview( b.recv_h[face], std::make_pair(0, n) ) );
      }
      const int n_batch = off[6];
      if( !n_batch ) continue;

      Kokkos::parallel_for( "boundary_p unpack",
        Kokkos::RangePolicy<>( 0, n_batch ), KOKKOS_LAMBDA( const int k ) {
          int face = 0;
          while( k >= off[face+1] ) face++;
          const particle_injector_t& pi = recv[face]( k - off[face] );
          const int id = pi.sp_id;
          if( id<0 || id>=nsp ) { Kokkos::atomic_add( &counters( G0 + G_DROPPED ), 1 ); return; }
          const sp_out_t& t = table( id );

          particle_t p = { pi.dx, pi.dy, pi.dz, pi.i, pi.ux, pi.uy, pi.uz, pi.w };
          particle_mover_t pmv;
          pmv.dispx = pi.dispx; pmv.dispy = pi.dispy; pmv.dispz = pi.dispz;
          pmv.i = 0; // Unused: the particle is held in p

          const int ret = move_p_kokkos_local<field_var::jfx, field_var::jfy, field_var::jfz>(
                  p, pmv, f_atomic, neighbor, rangel, rangeh,
                  nx, ny, nz, cx, cy, cz, t.q );

          float* out;
          size_t s1;
          if( ret ) {
            // Hit another non-local boundary: input for the next round
            const int j = Kokkos::atomic_fetch_add( &counters( R + R_REQUEUE + id ), 1 );
            if( j >= t.cap_requeue ) { Kokkos::atomic_add( &counters( G0 + G_OVERFLOW ), 1 ); return; }
            out = t.pc + j*t.pc_s0;  s1 = t.pc_s1;
            t.pci[j] = p.i;
            float* d = t.pm + j*t.pm_s0;
            d[ particle_mover_var::dispx*t.pm_s1 ] = pmv.dispx;
            d[ particle_mover_var::dispy*t.pm_s1 ] = pmv.dispy;
            d[ particle_mover_var::dispz*t.pm_s1 ] = pmv.dispz;
          }
          else {
            const int j = Kokkos::atomic_fetch_add( &counters( G0 + G_LANDED + id ), 1 );
            if( j >= t.cap_landed ) { Kokkos::atomic_add( &counters( G0 + G_OVERFLOW ), 1 ); return; }
            out = t.pr + j*t.pr_s0;  s1 = t.pr_s1;
            t.pri[j] = p.i;
          }
          out[ particle_var::dx*s1 ] = p.dx;
          out[ particle_var::dy*s1 ] = p.dy;
          out[ particle_var::dz*s1 ] = p.dz;
          out[ particle_var::ux*s1 ] = p.ux;
          out[ particle_var::uy*s1 ] = p.uy;
          out[ particle_var::uz*s1 ] = p.uz;
          out[ particle_var::w *s1 ] = p.w;
        });
    }

    MPI_Waitall( 6, data_send, MPI_STATUSES_IGNORE );

    // Particles requeued this round came from those received this round
    for( int id=0; id<nsp; id++ ) bound[id] = n_recv_total;
  }

  //--------------------------------------------------------------------------
  // Read back the results of all rounds
  //--------------------------------------------------------------------------

  read_counters( b, 0, n_counters );
  if( b.counters_h( G0 + G_DROPPED ) )
    WARNING(( "boundary_p: dropped %d particles (unknown boundary interaction "
              "or species)", b.counters_h( G0 + G_DROPPED ) ));
  if( b.counters_h( G0 + G_OVERFLOW ) )
    ERROR(( "boundary_p: %d received particles did not fit in the mover "
            "buffers; increase max_local_nm", b.counters_h( G0 + G_OVERFLOW ) ));
  const int Rl = (num_comm_round-1)*ROUND_SIZE;
  LIST_FOR_EACH( sp, sp_list ) {
    sp->nm          = b.counters_h( Rl + R_REQUEUE + sp->id ); // Still in flight: lost
    sp->num_to_copy = b.counters_h( G0 + G_LANDED  + sp->id );
  }
}
