// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   fix ID group lane/align eps [axis x|y|z]

   Keeps bonded chains in circumferential lanes of a cylinder with the given
   axis (default y): every bond i-j between two atoms of the group (1-2
   special neighbours, so the bond type does not matter and bonds created by
   fix bond/react are included) gets the nematic energy

     E = eps (t . a)^2,   t = (x_j - x_i) / |x_j - x_i|,   a = axis,

   which is zero for a bond perpendicular to the axis (clockwise or
   counter-clockwise alike) and eps for a bond along it. Force on i:
   F_i = 2 eps (t.a) (a - (t.a) t) / |r|, and the opposite on j; a couple
   per bond, no net force, it turns the bond towards the lane.

   Each rank computes the force on its own atoms from both bonds of the
   atom (via the special list and atom->map), so it works for newton_bond
   on and off without reverse communication; partner atoms must be owned or
   ghost atoms on the rank.

   Per-atom array (10 columns, valid on the steps the fix ran, i.e. every
   step; dump it as f_ID[1-10]):
     1-3  force of this fix on the atom
     4-6  total force on the atom just before this fix adds its own
          (pair, bond, angle, ... and the fixes defined before this one;
          under run_style respa summed over all levels)
     7-9  total torque on the atom just before this fix (0 without torque)
     10   energy of the atom (half of each of its bonds)
   Define it after the force fixes whose contribution should be in the
   snapshot (e.g. director/bind, tethers) and before the thermostat.

   Global scalar: the total energy; fix_modify energy yes adds it to the
   potential energy. Under run_style respa the force is applied on the
   outermost level (fix_modify respa to change; the snapshot is complete
   only on the outermost level). No virial contribution.
------------------------------------------------------------------------- */

#include "fix_lane_align.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_respa.h"
#include "math_extra.h"
#include "memory.h"
#include "modify.h"
#include "respa.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

static constexpr int NCOLS = 10;

/* ---------------------------------------------------------------------- */

FixLaneAlign::FixLaneAlign(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), eps(0.0), ilevel_respa(0), maxatom(0), store(nullptr),
    energy_local(0.0), energy_all(0.0), energy_flag(0), nmissing(0), last_warn(-1)
{
  if (narg < 4) utils::missing_cmd_args(FLERR, "fix lane/align", error);
  dynamic_group_allow = 1;
  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;
  peratom_flag = 1;
  size_peratom_cols = NCOLS;
  peratom_freq = 1;

  eps = utils::numeric(FLERR, arg[3], false, lmp);
  axis[0] = 0.0;
  axis[1] = 1.0;
  axis[2] = 0.0;

  int iarg = 4;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "axis") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix lane/align axis", error);
      axis[0] = axis[1] = axis[2] = 0.0;
      if (strcmp(arg[iarg + 1], "x") == 0) axis[0] = 1.0;
      else if (strcmp(arg[iarg + 1], "y") == 0) axis[1] = 1.0;
      else if (strcmp(arg[iarg + 1], "z") == 0) axis[2] = 1.0;
      else error->all(FLERR, "Fix lane/align axis must be x, y or z, got {}", arg[iarg + 1]);
      iarg += 2;
    } else error->all(FLERR, "Unknown fix lane/align keyword {}", arg[iarg]);
  }
}

/* ---------------------------------------------------------------------- */

FixLaneAlign::~FixLaneAlign()
{
  memory->destroy(store);
}

/* ---------------------------------------------------------------------- */

int FixLaneAlign::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixLaneAlign::init()
{
  if (!atom->molecular) error->all(FLERR, "Fix lane/align needs a molecular atom style (bonds)");
  if (atom->map_style == Atom::MAP_NONE) error->all(FLERR, "Fix lane/align needs an atom map");
  if (utils::strmatch(update->integrate_style, "^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels - 1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level, ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixLaneAlign::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style, "^respa")) {
    auto *respa = dynamic_cast<Respa *>(update->integrate);
    respa->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag, ilevel_respa, 0);
    respa->copy_f_flevel(ilevel_respa);
  } else {
    post_force(vflag);
  }
}

/* ---------------------------------------------------------------------- */

void FixLaneAlign::post_force(int /*vflag*/)
{
  snapshot_and_apply(-1);
}

/* ---------------------------------------------------------------------- */

void FixLaneAlign::post_force_respa(int /*vflag*/, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) snapshot_and_apply(ilevel);
}

/* ----------------------------------------------------------------------
   ilevel < 0: verlet; else the respa level being applied
------------------------------------------------------------------------- */

void FixLaneAlign::snapshot_and_apply(int ilevel)
{
  const int nlocal = atom->nlocal;
  if (atom->nmax > maxatom) {
    memory->destroy(store);
    maxatom = atom->nmax;
    memory->create(store, maxatom, NCOLS, "lane/align:store");
    array_atom = store;
  }

  double **x = atom->x;
  double **f = atom->f;
  double **torque = atom->torque_flag ? atom->torque : nullptr;
  int *mask = atom->mask;
  tagint **special = atom->special;
  int **nspecial = atom->nspecial;

  // forces and torques of the other respa levels (the current one is in atom->f)
  double ***f_level = nullptr, ***t_level = nullptr;
  int nlevels = 0;
  if (ilevel >= 0) {
    auto *fix_respa = dynamic_cast<FixRespa *>(modify->get_fix_by_id("RESPA"));
    if (!fix_respa) error->one(FLERR, "Fix lane/align: fix RESPA not found under run_style respa");
    f_level = fix_respa->f_level;
    if (fix_respa->store_torque) t_level = fix_respa->t_level;
    nlevels = fix_respa->nlevels;
  }

  energy_local = 0.0;
  energy_flag = 0;
  nmissing = 0;

  for (int i = 0; i < nlocal; i++) {
    double *s = store[i];
    for (int k = 0; k < NCOLS; k++) s[k] = 0.0;

    // snapshot before this fix
    s[3] = f[i][0];
    s[4] = f[i][1];
    s[5] = f[i][2];
    if (torque) {
      s[6] = torque[i][0];
      s[7] = torque[i][1];
      s[8] = torque[i][2];
    }
    for (int l = 0; l < nlevels; l++) {
      if (l == ilevel) continue;
      s[3] += f_level[i][l][0];
      s[4] += f_level[i][l][1];
      s[5] += f_level[i][l][2];
      if (t_level) {
        s[6] += t_level[i][l][0];
        s[7] += t_level[i][l][1];
        s[8] += t_level[i][l][2];
      }
    }

    if (!(mask[i] & groupbit)) continue;

    const int n12 = nspecial[i][0];
    for (int k = 0; k < n12; k++) {
      int j = atom->map(special[i][k]);
      if (j < 0) {
        nmissing++;
        continue;
      }
      j = domain->closest_image(i, j);
      if (!(mask[j] & groupbit)) continue;
      double r[3];
      MathExtra::sub3(x[j], x[i], r);
      const double len = MathExtra::len3(r);
      if (len <= 0.0) continue;
      double t[3];
      MathExtra::scale3(1.0 / len, r, t);
      const double c = MathExtra::dot3(t, axis);
      const double coef = 2.0 * eps * c / len;
      for (int d = 0; d < 3; d++) s[d] += coef * (axis[d] - c * t[d]);
      s[9] += 0.5 * eps * c * c;
    }

    f[i][0] += s[0];
    f[i][1] += s[1];
    f[i][2] += s[2];
    energy_local += s[9];
  }

  if (nmissing && update->ntimestep != last_warn) {
    last_warn = update->ntimestep;
    error->warning(FLERR, "Fix lane/align: {} bonded partners not found on rank {} at step {}"
                   " (increase comm_modify cutoff)", nmissing, comm->me, update->ntimestep);
  }
}

/* ---------------------------------------------------------------------- */

double FixLaneAlign::compute_scalar()
{
  if (energy_flag == 0) {
    MPI_Allreduce(&energy_local, &energy_all, 1, MPI_DOUBLE, MPI_SUM, world);
    energy_flag = 1;
  }
  return energy_all;
}

/* ---------------------------------------------------------------------- */

double FixLaneAlign::memory_usage()
{
  return (double) maxatom * NCOLS * sizeof(double);
}
