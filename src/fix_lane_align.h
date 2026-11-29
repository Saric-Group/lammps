/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(lane/align,FixLaneAlign);
// clang-format on
#else

#ifndef LMP_FIX_LANE_ALIGN_H
#define LMP_FIX_LANE_ALIGN_H

#include "fix.h"

namespace LAMMPS_NS {

class FixLaneAlign : public Fix {
 public:
  FixLaneAlign(class LAMMPS *, int, char **);
  ~FixLaneAlign() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;
  void post_force_respa(int, int, int) override;
  double compute_scalar() override;
  double memory_usage() override;

 protected:
  double eps;
  double axis[3];
  int ilevel_respa;
  int maxatom;
  double **store;    // per atom: lane force (3), force before (3), torque before (3), lane energy
  double energy_local, energy_all;
  int energy_flag;
  int nmissing;      // bonded partners not found on this rank in the last call
  bigint last_warn;

  void snapshot_and_apply(int);
};

}    // namespace LAMMPS_NS

#endif
#endif
