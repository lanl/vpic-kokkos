//========================================================================
// LPI benchmark deck based on SBS single speckle simulations from Albright,
// Yin, Bowers, and Bergen, Physics of Plasmas, 2016.  Results from a version
// of this deck are reported in Bird, Tan, Luedtke, Harrell, Taufer, and
// Albright, IEEE Transactions on Parallel and Distributed Systems, 2021.
//
// A uniform, thermal electron-ion plasma fills the box and a Gaussian laser is injected from
// the low-x face.  The laser amplitude ramps linearly from zero to full
// strength over the whole run, regardless of the length of the run.
//
// Problem size, decomposition, run length, and wall-clock limits are set on
// the command line so one binary can be sized to fill each platform:
//
//   srun -n 4 ./benchmark.Linux --tx 1 --ty 2 --tz 2 --nx 400 --nppc 100
//
//   --tx --ty --tz   MPI decomposition; product must equal the rank count
//                    (default 8 4 4), and each must divide respective nxyz.
//   --nx --ny --nz   Global cells; Cell size is fixed, so this sets
//                    the physical box size, not the resolution, and dt does
//                    not change.
//   --nppc           Macroparticles per cell per species (default 80)
//   --nsteps         Time steps (default 1000)
//   --sort-interval  Steps between electron sorts; ions sort half as often
//                    (default 25; 0 turns sorting off)
//   --max-time       Soft wall-clock limit in seconds, counting
//                    initialization.  Ends the run cleanly and logs an
//                    estimate of the full run time (default 0, off).
//   --kill-time      Hard limit in seconds; every rank exits with status 124
//                    and no estimate.  Catches hangs (default 1.5*max-time).
//                    Hangs before the deck starts, e.g., in MPI or Kokkos
//                    initialization, are not caught; also use srun -t.
//
// Scott V. Luedtke, XCP-6, 1/7/21
//========================================================================

// Field, hydro, and energies dumps.  Off for benchmarking; turn on to check
// that a build produces correct physics.
#define ENABLE_OUTPUT 0

#include <csignal>
#include <unistd.h>

begin_globals {
  // Laser
  double emax;                   // Peak E field at the entrance
  double omega_0;                // Laser frequency
  double lambda;                 // Wavelength
  double waist;                  // Beam waist at focus
  double width;                  // Beam width at the entrance
  double xfocus;                 // Distance from the entrance to the focus
  double ycenter, zcenter;       // Beam center on the entrance
  double mask;                   // Drive zero beyond mask*width from center

  double xmin, xmax, ymin, ymax, zmin, zmax; // Global geometry

  // Run control
  int    requested_steps;        // num_step before any early stop
  double max_time;               // Soft wall-clock limit (s), 0 for none
  double advance_start;          // uptime() when the advance loop began

  // Output
  int    energies_interval;
  int    field_interval;
  DumpParameters fdParams;
  DumpParameters hedParams;
  DumpParameters hI2dParams;
  std::vector<DumpParameters *> outputParams;
};

// Return the value following key on the command line, or default_val if key is
// absent.  Unlike strip_cmdline_*, this leaves argv untouched; the deck's argc
// is a copy, so compacting the shared argv would desync main()'s argc from it.
static double cmdline_value(int argc, char ** argv, const char * key,
                            double default_val) {
  for (int i=1; i<argc-1; i++)
    if (!strcmp(argv[i], key)) default_val = atof(argv[i+1]);
  return default_val;
}

// Hard limit: SIGALRM handler for --kill-time.  Only async-signal-safe calls.
static void kill_time_handler(int) {
  const char msg[] = "\n*** BENCHMARK KILLED: --kill-time exceeded (hung or "
                     "far too slow); no time estimate available\n";
  write(STDERR_FILENO, msg, sizeof(msg)-1);
  _exit(124);
}

begin_initialization {
  //--------------------------------------------------------------------------
  // Command line

  int    topology_x = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--tx", 8);
  int    topology_y = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--ty", 4);
  int    topology_z = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--tz", 4);
  // Floating point to avoid a lot of casting
  double nx         = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--nx", 200);
  double ny         = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--ny", 100);
  double nz         = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--nz", 100);
  double nppc       = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--nppc", 80);

  // Below are some details that were used for performance comparrison tests.
  // You can ignore it and still get mostly fair results.

  // Adjust nppc to account for the iv_region
  // What we want is for the most-loaded rank to have particles equal to
  // 80*(total cells that would fill the domain volume if total resolution is
  // 200^3) including the iv_region (excluding ghost cells).  On 8 ranks with a
  // 2x2x2 configuration, this is pretty easy: Each rank has 3 faces that
  // neighbor other ranks and 3 that are on the boundary, and so have to fit
  // 80*100^3 particles in (100-2)^3 cells, meaning we adjust nppc like this:
  // double nppc = 80.*double(pow(100,3))/(98.*98.*98.);
  // When all of the topologies are >= 3, there is at least one center rank
  // with no boundary, and therefore no iv_region, so if the overall resolution
  // stays at 200^3, we can simply set nppc like we would naively expect:
  //double nppc = 80;

  // When we're on Rome and have 8*64 ranks, the math works out really well.
  // 8*64=8x8x8, and 8 divides 200 so decompose 8x8x8 and set nppc=80.

  // Cascade Lake probably won't be as fun.  We've got 28*8=224 ranks.  Wait,
  // do we even want to run one rank per core?  Is that best in the Kokkos
  // version?  Bob guesses yes, so we'd better at least test it.  So, we've got
  // 224 ranks, and 7 is a factor of 224, and last I checked, that doesn't
  // divide 200.  Now, we could "cheat" and not use all the cores, but that's
  // not the most fair.  Better is to tweak the resolution and adjust nppc so
  // there are the same number of particles as in a 200^3 run.  (I can't
  // imagine this affecting the physics significantly.  I also fixed the number
  // of steps to 5000, so we don't have to worry about the CFL condition
  // changing how long we run for.)  The closest multiple of 7 to 200 is 203,
  // so lets make ny=203.  (ny is my least favorite.)  It's easy enough to
  // figure out the rest of the topology in this case.  Let's pick 4x7x8 for
  // 200x203x200.  Now before we had 80*200^3 particles, and we want to keep
  // that total.  Easy:
  //double nppc = 80.*pow(200.,3)/(200.*203.*200);
  // And we don't need to adjust this further because all the topologies are >=
  // 3

  int    nsteps     = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--nsteps", 1000);
  double max_time   = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--max-time", 0);
  double kill_time  = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                    "--kill-time", 1.5*max_time);
  int    sort_interval = cmdline_value(num_cmdline_arguments, cmdline_argument,
                                       "--sort-interval", 25);

  if ( topology_x*topology_y*topology_z != nproc() )
    ERROR(("Topology %dx%dx%d (--tx --ty --tz) does not match %d ranks",
           topology_x, topology_y, topology_z, nproc()));
  if ( int(nx)%topology_x || int(ny)%topology_y || int(nz)%topology_z )
    ERROR(("Grid %dx%dx%d (--nx --ny --nz) not divisible by topology %dx%dx%d",
           int(nx), int(ny), int(nz), topology_x, topology_y, topology_z));
  if ( nx<1 || ny<1 || nz<1 || nppc<=0 || nsteps<1 )
    ERROR(("Grid, nppc, and nsteps must be positive"));
  if ( max_time<0 || kill_time<0 )
    ERROR(("--max-time and --kill-time must be non-negative"));
  if ( sort_interval<0 )
    ERROR(("--sort-interval must be non-negative"));

  if ( kill_time>0 ) {
    signal(SIGALRM, kill_time_handler);
    alarm((unsigned int)ceil(kill_time));
  }

  //--------------------------------------------------------------------------
  // Units.  Inputs are in SI and converted to code units, where
  // e = c = eps0 = m_e = 1.

  // Exact
  const double h_SI   = 6.62607015e-34;  // J s
  const double e_SI   = 1.602176634e-19; // C
  const double c_SI   = 2.99792458e8;    // m / s
  // Not exact
  const double fine_structure = 7.2973525693e-3; // Unitless
  const double m_e_SI = 9.1093837015e-31; // kg
  const double mp_me  = 1836.15267343;    // Proton to electron mass ratio
  // Derived
  double eps0_SI = e_SI*e_SI/(2.*fine_structure*h_SI*c_SI);
  double hbar_SI = h_SI/(2.*M_PI);

  double e_c    = 1;
  double c_c    = 1;
  double eps0_c = 1;
  double m_e_c  = 1;
  double charge_to_SI = e_SI/e_c;
  double mass_to_SI   = m_e_SI/m_e_c;
  // This constrains Planck's constant, from which we can build a length and a
  // time
  double hbar_c       = e_c*e_c/(4.*M_PI*eps0_c*c_c*fine_structure);
  double length_c     = hbar_c/(m_e_c*c_c);
  double length_SI    = hbar_SI/(m_e_SI*c_SI);
  double length_to_SI = length_SI/length_c;
  double time_c       = hbar_c/(m_e_c*c_c*c_c);
  double time_SI      = hbar_SI/(m_e_SI*c_SI*c_SI);
  double time_to_SI   = time_SI/time_c;
  double E_to_SI = mass_to_SI*length_to_SI/(pow(time_to_SI,2)*charge_to_SI);

  //--------------------------------------------------------------------------
  // Physical parameters

  double n_e_over_n_crit    = 0.05;       // Electron density / critical density
  double laser_intensity_SI = 2.5e20;     // W/m^2
  double lambda_SI          = 527e-9;     // Laser wavelength
  double w0_SI              = 4e-6;       // Beam waist

  // Box size scales with the cell count at fixed cell size (13.3 nm cubes)
  double Lx_SI = (80e-6/60.)*2.*(nx/200.);
  double Ly_SI = (20e-6/15.)*1.*(ny/100.);
  double Lz_SI = (20e-6/15.)*1.*(nz/100.);
  double dist_to_focus = Lx_SI/2.;        // The origin is at the focus

  double T_e = 600. * e_SI;               // k_B*T in J; e_SI converts eV to J
  double T_i = 150. * e_SI;

  // Fully ionized nitrogen.
  double A_I2 = 14;
  double Z_I2 = 7;

  //--------------------------------------------------------------------------
  // Numerical parameters

  int    rng_seed = 9818272;
  double iv_thick = 2;    // Thickness of the particle-free layer, in cells
  double cfl_req  = 0.98; // Fraction of the Courant limit
  double damp     = 0.0;  // Radiation damping

  //--------------------------------------------------------------------------
  // Derived quantities

  double omega_L_SI    = 2.*M_PI*c_SI/lambda_SI;
  double ncr_SI        = pow(omega_L_SI,2)*eps0_SI*m_e_SI/pow(e_SI,2);
  double wpe_SI        = sqrt(n_e_over_n_crit*ncr_SI*pow(e_SI,2)
                              /(eps0_SI*m_e_SI));
  double skin_depth_SI = c_SI/wpe_SI;
  double n_e_SI        = n_e_over_n_crit*ncr_SI;
  double debye_SI      = sqrt(eps0_SI*T_e/(n_e_SI*e_SI*e_SI));

  double m_I2_SI = A_I2*mp_me*m_e_SI;
  double m_I2_c  = m_I2_SI/mass_to_SI;

  // Relativistically corrected average momentum in each dimension.  In 3D the
  // average energy is 3/2 the temperature.  VPIC uses normalized momentum,
  // not momentum in code units.
  double c2  = c_SI*c_SI;
  double E_e = T_e*1.5;
  double E_i = T_i*1.5;
  double px_e_SI    = sqrt(1./3.)*sqrt(E_e*E_e+2.*E_e*m_e_SI*c2)/c_SI;
  double px_I2_SI   = sqrt(1./3.)*sqrt(E_i*E_i+2.*E_i*m_I2_SI*c2)/c_SI;
  double px_e_norm  = px_e_SI/(m_e_SI*c_SI);
  double px_I2_norm = px_I2_SI/(m_I2_SI*c_SI);

  // Code units.  The box is built from the cell size, rather than converting
  // the SI box length directly, because each rank gets a number of cells and
  // a cell size, not a length.
  double dx = Lx_SI/nx / length_to_SI;
  double dy = Ly_SI/ny / length_to_SI;
  double dz = Lz_SI/nz / length_to_SI;
  double Lx = nx*dx;
  double Ly = ny*dy;
  double Lz = nz*dz;

  global->xmin = -dist_to_focus / length_to_SI;
  global->xmax = global->xmin + Lx;
  global->ymin = -.5*Ly;
  global->ymax = global->ymin + Ly;
  global->zmin = -.5*Lz;
  global->zmax = global->zmin + Lz;

  double dt = cfl_req*courant_length(Lx, Ly, Lz, nx, ny, nz);

  // Laser
  double lambda   = lambda_SI / length_to_SI;
  double xfocus   = dist_to_focus / length_to_SI;
  double waist    = w0_SI / length_to_SI;
  double ycenter  = 0;
  double zcenter  = 0;
  double mask     = 2.8;
  double Rayleigh = M_PI*waist*waist/lambda;
  double width    = waist*sqrt(1.+pow(xfocus/Rayleigh,2));
  double omega_0  = omega_L_SI * time_to_SI;
  double emax     = sqrt(2.*laser_intensity_SI/(c_SI*eps0_SI)) / E_to_SI;
  emax = emax*(waist/width); // At the entrance, for a 3D Gaussian

  // Particles.  Ne is the number of macroparticles per species on a rank with no boundary (iv_region), on average.
  double Ne  = nppc*nx*ny*nz;
  Ne = trunc_granular(Ne, nproc());   // Divisible by the number of ranks
  double Npe = n_e_SI * Lx_SI*Ly_SI*Lz_SI; // Physical electrons in the box
  double qe  = -Npe/Ne;                    // Charge per macro electron
  double qi  = -qe;                        // Charge per macro ion

  // Output intervals
  int energies_interval = 200;
  int field_interval    = 500;
  // Only reported in params.txt for the plotters; this deck has no spectra
  int spectra_interval  = int(300e-15 / time_to_SI / dt);

  //--------------------------------------------------------------------------
  // Parameters file for some plotters.  Plotters depend on the line order, so
  // only add lines at the end.

  if ( rank()==0 ) {
    FILE * out = fopen("params.txt", "w");
    fprintf(out, "# Parameter file used for plotters.\n");
    fprintf(out, "%.17e   Code time to SI conversion factor\n", time_to_SI);
    fprintf(out, "%.17e   Code length to SI conversion factor\n", length_to_SI);
    fprintf(out, "%.17e   Code mass to SI conversion factor\n", mass_to_SI);
    fprintf(out, "%.17e   Code charge to SI conversion factor\n", charge_to_SI);
    fprintf(out, "%.17e   Time step (dt), SI\n", dt*time_to_SI);
    fprintf(out, "%d   Number of steps in the entire simulation\n", nsteps);
    fprintf(out, "%.17e   Laser wavelength, SI\n", lambda_SI);
    fprintf(out, "%.17e   Ratio of electron to critical density\n",
            n_e_over_n_crit);
    fprintf(out, "%.17e   Box size x, meters\n", Lx_SI);
    fprintf(out, "%.17e   Box size y, meters\n", Ly_SI);
    fprintf(out, "%.17e   Box size z, meters\n", Lz_SI);
    fprintf(out, "%.17e   Low box corner x, meters\n",
            global->xmin*length_to_SI);
    fprintf(out, "%.17e   Low box corner y, meters\n",
            global->ymin*length_to_SI);
    fprintf(out, "%.17e   Low box corner z, meters\n",
            global->zmin*length_to_SI);
    fprintf(out, "%d   Number of cells in x\n", int(nx));
    fprintf(out, "%d   Number of cells in y\n", int(ny));
    fprintf(out, "%d   Number of cells in z\n", int(nz));
    fprintf(out, "%d   Number of domains in x\n", topology_x);
    fprintf(out, "%d   Number of domains in y\n", topology_y);
    fprintf(out, "%d   Number of domains in z\n", topology_z);
    fprintf(out, "%d   Grid data output stride in x\n", 1);
    fprintf(out, "%d   Grid data output stride in y\n", 1);
    fprintf(out, "%d   Grid data output stride in z\n", 1);
    fprintf(out, "%d   Field interval\n", field_interval);
    fprintf(out, "%d   Energies interval\n", energies_interval);
    fprintf(out, "%d   Tracer interval\n", 0);
    fprintf(out, "%d   Restart interval\n", 0);
    fprintf(out, "%d   Number of tracers per species\n", 0);
    fprintf(out, "%d   Number of tracer species\n", 0);
    fprintf(out, "%d   Number of variables per tracer (possibly wrong)\n", 0);
    fprintf(out, "%d   Number of ranks\n", nproc());
    fprintf(out, "%d   Number of bins in the spectra\n", 0);
    fprintf(out, "%.17e   Spec max for electron, code units (gamma-1)\n", 0.);
    fprintf(out, "%.17e   Spec max for I2, code units (gamma-1)\n", 0.);
    fprintf(out, "%d   Spectra Interval\n", spectra_interval);
    fprintf(out, "%d   This is my rank\n", rank());
    fclose(out);
  }

  sim_log("***** Simulation parameters *****");
  sim_log("* Processors:                    "<<nproc());
  sim_log("* Topology:                      "<<topology_x<<" "<<topology_y
          <<" "<<topology_z);
  sim_log("* Time step, run time, nsteps:   "<<dt*time_to_SI<<" "
          <<nsteps*dt*time_to_SI<<" "<<nsteps);
  sim_log("* Sort interval, electrons, ions: "<<sort_interval<<" "
          <<2*sort_interval);
  sim_log("* Debye length (SI):             "<<debye_SI);
  sim_log("* Electron skin depth (SI):      "<<skin_depth_SI);
  sim_log("* dx, dy, dz (SI):               "<<dx*length_to_SI<<" "
          <<dy*length_to_SI<<" "<<dz*length_to_SI);
  sim_log("* Cells per Debye length:        "<<debye_SI/(dx*length_to_SI)<<" "
          <<debye_SI/(dy*length_to_SI)<<" "<<debye_SI/(dz*length_to_SI));
  sim_log("* Cells per skin depth:          "
          <<skin_depth_SI/(dx*length_to_SI)<<" "
          <<skin_depth_SI/(dy*length_to_SI)<<" "
          <<skin_depth_SI/(dz*length_to_SI));
  sim_log("* Cells per wavelength:          "<<lambda/dx<<" "<<lambda/dy<<" "
          <<lambda/dz);
  sim_log("* Lx, Ly, Lz (SI):               "<<Lx*length_to_SI<<" "
          <<Ly*length_to_SI<<" "<<Lz*length_to_SI);
  sim_log("* nx, ny, nz:                    "<<nx<<" "<<ny<<" "<<nz);
  sim_log("* Physical/macro electron:       "<<fabs(qe));
  sim_log("* Physical/macro I2:             "<<qi/Z_I2);
  sim_log("* Macroparticles/species:        "<<Ne);
  sim_log("* Macroparticles/species/rank:   "<<Ne/nproc());
  sim_log("* Macroparticles/cell/species:   "<<nppc);
  sim_log("* Omega_0, Omega_pe (SI):        "<<omega_L_SI<<" "<<wpe_SI);
  sim_log("* Plasma density (m^-3), ne/nc:  "<<n_e_SI<<" "<<n_e_over_n_crit);
  sim_log("* Vac wavelength, I_laser (SI):  "<<lambda_SI<<" "
          <<laser_intensity_SI);
  sim_log("* T_e, T_i (eV):                 "<<T_e/e_SI<<" "<<T_i/e_SI);
  sim_log("* m_e, m_I2 (code units):        "<<m_e_c<<" "<<m_I2_c);
  sim_log("* Radiation damping:             "<<damp);
  sim_log("* Fraction of Courant limit:     "<<cfl_req);
  sim_log("* emax at entrance, focus:       "<<emax<<" "<<emax*width/waist);
  sim_log("* waist, width, xfocus:          "<<waist<<" "<<width<<" "<<xfocus);
  sim_log("* ycenter, zcenter, mask:        "<<ycenter<<" "<<zcenter<<" "
          <<mask);
  sim_log("* energies_interval:             "<<energies_interval);
  sim_log("* field_interval:                "<<field_interval);
  sim_log("* Random number base seed:       "<<rng_seed);
  sim_log("* Wall-clock limits (s):         "<<max_time<<" soft, "
          <<kill_time<<" hard (0 is off)");
  sim_log("*********************************");

  //--------------------------------------------------------------------------
  // High-level simulation parameters

  num_step             = nsteps;
  status_interval      = 50;
  sync_shared_interval = 100;
  clean_div_e_interval = 100;
  clean_div_b_interval = 100;
  verbose              = 0;
  // Run the field injection on the device without copying fields to the host
  kokkos_field_injection      = true;
  field_injection_interval    = 1;
  particle_injection_interval = -1;
  current_injection_interval  = -1;

  global->emax              = emax;
  global->omega_0           = omega_0;
  global->lambda            = lambda;
  global->waist             = waist;
  global->width             = width;
  global->xfocus            = xfocus;
  global->ycenter           = ycenter;
  global->zcenter           = zcenter;
  global->mask              = mask;
  global->requested_steps   = nsteps;
  global->max_time          = max_time;
  global->energies_interval = energies_interval;
  global->field_interval    = field_interval;

  //--------------------------------------------------------------------------
  // Grid: absorbing fields and reflecting particles on all sides

  grid->dx   = dx;
  grid->dy   = dy;
  grid->dz   = dz;
  grid->dt   = dt;
  grid->cvac = c_c;
  grid->eps0 = eps0_c;

  define_absorbing_grid( global->xmin, global->ymin, global->zmin,
                         global->xmax, global->ymax, global->zmax,
                         nx, ny, nz,
                         topology_x, topology_y, topology_z,
                         reflect_particles );

  //--------------------------------------------------------------------------
  // Species.  The Kokkos version of VPIC does not resize the particle or
  // mover buffers, so they must be large enough here.

  double over_alloc_fac = 1.3;
  double max_local_np   = over_alloc_fac*nppc*nx*ny*nz/nproc();
  double max_local_nm   = max_local_np / 10.0;

  // Sort every 25 steps for electrons, 50 for ions (--sort-interval changes
  // the electron interval; ions stay at twice it)
  species_t * electron = define_species("electron", -1.*e_c, m_e_c,
                                        max_local_np, max_local_nm,
                                        sort_interval, 0);
  species_t * ion_I2   = define_species("I2", Z_I2*e_c, m_I2_c,
                                        max_local_np, max_local_nm,
                                        2*sort_interval, 0);

  //--------------------------------------------------------------------------
  // Materials and the particle-free boundary layer, which reflects particles

  define_material( "vacuum", 1 );
  define_field_array( NULL, damp );

# define iv_region ( x<global->xmin+dx*iv_thick || x>global->xmax-dx*iv_thick \
                  || y<global->ymin+dy*iv_thick || y>global->ymax-dy*iv_thick \
                  || z<global->zmin+dz*iv_thick || z>global->zmax-dz*iv_thick )

  set_region_bc( iv_region, reflect_particles, reflect_particles,
                 reflect_particles );

  //--------------------------------------------------------------------------
  // Load a uniform plasma, one electron and one ion at each position

  sim_log( "Loading particles" );
  seed_entropy( rng_seed );
  double xmin = grid->x0, xmax = grid->x0 + grid->nx*grid->dx;
  double ymin = grid->y0, ymax = grid->y0 + grid->ny*grid->dy;
  double zmin = grid->z0, zmax = grid->z0 + grid->nz*grid->dz;
  repeat( Ne/nproc() ) {
    double x = uniform( rng(0), xmin, xmax );
    double y = uniform( rng(0), ymin, ymax );
    double z = uniform( rng(0), zmin, zmax );
    if ( iv_region ) continue;
    // Weights are the number of physical particles per macroparticle
    inject_particle( electron, x, y, z,
                     normal( rng(0), 0, px_e_norm ),
                     normal( rng(0), 0, px_e_norm ),
                     normal( rng(0), 0, px_e_norm ), fabs(qe), 0, 0 );
    inject_particle( ion_I2, x, y, z,
                     normal( rng(0), 0, px_I2_norm ),
                     normal( rng(0), 0, px_I2_norm ),
                     normal( rng(0), 0, px_I2_norm ), fabs(qi)/Z_I2, 0, 0 );
  }

  //--------------------------------------------------------------------------
  // Output.  Banded format stores each variable contiguously, which is
  // easier for ParaView.

  sprintf(global->fdParams.baseDir, "field");
  sprintf(global->fdParams.baseFileName, "fields");
  global->fdParams.format = band;
  global->fdParams.output_variables( electric | magnetic );
  global->outputParams.push_back(&global->fdParams);

  sprintf(global->hedParams.baseDir, "ehydro");
  sprintf(global->hedParams.baseFileName, "e_hydro");
  global->hedParams.format = band;
  global->hedParams.output_variables( current_density | charge_density |
                                      momentum_density | ke_density |
                                      stress_tensor );
  global->outputParams.push_back(&global->hedParams);

  sprintf(global->hI2dParams.baseDir, "I2hydro");
  sprintf(global->hI2dParams.baseFileName, "I2_hydro");
  global->hI2dParams.format = band;
  global->hI2dParams.output_variables( current_density | charge_density |
                                       momentum_density | ke_density |
                                       stress_tensor );
  global->outputParams.push_back(&global->hI2dParams);

  for (auto p : global->outputParams)
    p->stride_x = p->stride_y = p->stride_z = 1;

  sim_log("*** Finished with user-specified initialization ***");
}

begin_diagnostics {
  // Soft wall-clock limit.  uptime() is collective and returns the same value
  // on every rank, so all ranks agree on when to stop.  It is only checked
  // every 10 steps to keep the extra allreduce out of the timing.  Lowering
  // num_step lets the run end through the normal path, keeping the profile.
  if ( global->max_time>0 && step()<global->requested_steps
       && step()%10==0 ) {
    double now = uptime();
    if ( step()==0 ) global->advance_start = now;
    if ( now>global->max_time ) {
      if ( step()==0 ) {
        // Initialization alone used the budget.  Take a few steps for an
        // estimate; a single step is dominated by first-step warm-up.
        num_step = std::min(10, global->requested_steps);
        sim_log("*** BENCHMARK TIMEOUT: --max-time "<<global->max_time
                <<" s exceeded during initialization ("<<now<<" s); "
                "running "<<num_step<<" steps for an estimate");
      } else {
        double per_step    = (now - global->advance_start)/step();
        double est_advance = per_step*global->requested_steps;
        sim_log("*** BENCHMARK TIMEOUT: --max-time "<<global->max_time
                <<" s exceeded after "<<step()<<" of "
                <<global->requested_steps<<" steps ("<<now<<" s elapsed, "
                <<global->advance_start<<" s in initialization)");
        sim_log("*** Estimated full advance time: "<<est_advance<<" s ("
                <<per_step<<" s/step); with initialization: "
                <<global->advance_start + est_advance<<" s");
        num_step = step();
        global->max_time = 0; // Done; don't check again
      }
    }
  }

#if ENABLE_OUTPUT
  if ( step()==0 && rank()==0 ) {
    dump_mkdir("rundata");
    dump_mkdir("field");
    dump_mkdir("ehydro");
    dump_mkdir("I2hydro");
    global_header("global", global->outputParams);
  }

  if ( step()%global->energies_interval==0 )
    dump_energies( "rundata/energies", step()==0 ? 0 : 1 );

  if ( step()%global->field_interval==0 ) {
    field_dump( global->fdParams );
    hydro_dump( "electron", global->hedParams );
    hydro_dump( "I2", global->hI2dParams );
  }
#endif
}

begin_particle_injection {
  // No particle injection for this simulation
}

begin_current_injection {
  // No current injection for this simulation
}

begin_field_injection {
  // Inject a Gaussian beam with E along y from the low-x boundary, using
  // scalar diffraction theory for the beam source.

  if ( grid->x0>=float(global->xmin)+0.5*grid->dx ) return; // Not on low x

  double alpha      = grid->cvac*grid->dt/grid->dx;
  double emax_coeff = (4/(1+alpha))*global->omega_0*grid->dt*global->emax;
  double t          = grid->dt*step();
  // Linear ramp over the requested run.  Not num_step, which a --max-time
  // stop can lower.
  double ramp       = t/(global->requested_steps*grid->dt);
  double prefactor  = emax_coeff*sqrt(2.0/M_PI); // Wave norm at edge of box
  double rl         = M_PI*global->waist*global->waist/global->lambda;
  double h          = global->xfocus/rl;  // Distance / Rayleigh length

  int    ny        = grid->ny;
  int    nz        = grid->nz;
  int    sy        = grid->sy;
  int    sz        = grid->sz;
  float  dy        = grid->dy;
  float  dz        = grid->dz;
  float  width     = global->width;
  float  omega_0   = global->omega_0;
  float  dy_offset = grid->y0 - float(global->ycenter);
  float  dz_offset = grid->z0 - float(global->zcenter);
  double mask2     = pow(float(global->mask)*width, 2);

  k_field_t& kfield = field_array->k_f_d;

  Kokkos::MDRangePolicy<Kokkos::Rank<2>> left_edge({1, 1}, {nz+2, ny+1});
  Kokkos::parallel_for("Field injection", left_edge,
    KOKKOS_LAMBDA(const int iz, const int iy) {
      auto DY    = ( (iy-0.5)*dy + dy_offset );
      if (ny==1) DY = 0.;
      auto DZ    = ( (iz-1  )*dz + dz_offset );
      auto R2    = ( DY*DY + DZ*DZ );
      auto PHASE = ( omega_0*t + h*R2/(width*width) );
      auto MASK  = ( R2<=mask2 ? 1 : 0 );
      kfield(1+sy*iy+sz*iz, field_var::ey) +=
        prefactor * cos(PHASE) * exp(-R2/(width*width)) * MASK * ramp;
    });
}

begin_particle_collisions {
  // No particle collisions for this simulation
}
