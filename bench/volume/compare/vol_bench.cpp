// PVFMM's volume FMM on FlexibleFMM's 3D box-code test problems (bench/volume/compare),
// timed stage by stage. Error: max |u - u_exact| over the (q+1)^3 Chebyshev points
// of every leaf, no mean subtracted (CheckChebOutput subtracts it, for periodic runs).
#include <pvfmm_common.hpp>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <cmath>
#include <algorithm>
#include <array>
#include <fstream>
#include <vector>
#include <fmm_cheb.hpp>
#include <fmm_node.hpp>
#include <fmm_tree.hpp>
#include <cheb_node.hpp>
#include <utils.hpp>

// two Gaussians u = a exp(-r^2/s^2), f = -Lap u (FlexibleFMM's `two3`)
static const double LG[2][5] = {{0.40, 0.45, 0.52, 0.06, 1.0}, {0.62, 0.57, 0.44, 0.03, 0.7}};
// Stokes flow u = sum rot(-2a/s^2 g d), rot(v) = v x n, f = -Lap u + grad p, p = b g (`flow3`)
static const double SG[2][6] = {{0.40, 0.45, 0.52, 0.06, 1.0, 0.7}, {0.62, 0.57, 0.44, 0.035, 0.6, -1.0}};

template <class Real_t> void lap_f(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (auto& g : LG) {
      double d0 = x[3*i] - g[0], d1 = x[3*i+1] - g[1], d2 = x[3*i+2] - g[2];
      double r2 = d0*d0 + d1*d1 + d2*d2, s2 = g[3]*g[3];
      if (r2 < 40*s2) s += g[4] * (6/s2 - 4*r2/(s2*s2)) * std::exp(-r2/s2);
    }
    out[i] = s;
  }
}
template <class Real_t> void lap_u(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (auto& g : LG) {
      double d0 = x[3*i] - g[0], d1 = x[3*i+1] - g[1], d2 = x[3*i+2] - g[2];
      double r2 = d0*d0 + d1*d1 + d2*d2, s2 = g[3]*g[3];
      if (r2 < 40*s2) s += g[4] * std::exp(-r2/s2);
    }
    out[i] = s;
  }
}
static void rot(const double v[3], double w[3]) {  // v x n, n = (1,2,-1)/sqrt(6)
  const double k = 1/std::sqrt(6.0), n0 = k, n1 = 2*k, n2 = -k;
  w[0] = v[1]*n2 - v[2]*n1; w[1] = v[2]*n0 - v[0]*n2; w[2] = v[0]*n1 - v[1]*n0;
}
template <class Real_t> void sto_f(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double o[3] = {0, 0, 0};
    for (auto& g : SG) {
      double d[3] = {x[3*i] - g[0], x[3*i+1] - g[1], x[3*i+2] - g[2]};
      double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2], s2 = g[3]*g[3], e = std::exp(-r2/s2);
      double c = g[4] * e * (4*5/(s2*s2) - 8*r2/(s2*s2*s2)), v[3] = {c*d[0], c*d[1], c*d[2]}, w[3];
      rot(v, w);
      for (int a = 0; a < 3; a++) o[a] += -w[a] - 2*g[5]/s2 * e * d[a];
    }
    for (int a = 0; a < 3; a++) out[3*i+a] = o[a];
  }
}
template <class Real_t> void sto_u(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double o[3] = {0, 0, 0};
    for (auto& g : SG) {
      double d[3] = {x[3*i] - g[0], x[3*i+1] - g[1], x[3*i+2] - g[2]};
      double r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2], s2 = g[3]*g[3], c = -2*g[4]/s2 * std::exp(-r2/s2);
      double v[3] = {c*d[0], c*d[1], c*d[2]}, w[3];
      rot(v, w);
      for (int a = 0; a < 3; a++) o[a] += w[a];
    }
    for (int a = 0; a < 3; a++) out[3*i+a] = o[a];
  }
}

// -test 4: the Gaussians of many3.jl, "cx cy cz s a" per line of the file given by -g
static std::vector<std::array<double, 5>> MG;
template <class Real_t> void many_f(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (auto& g : MG) {
      double d0 = x[3*i] - g[0], d1 = x[3*i+1] - g[1], d2 = x[3*i+2] - g[2];
      double r2 = d0*d0 + d1*d1 + d2*d2, s2 = g[3]*g[3];
      if (r2 < 40*s2) s += g[4] * (6/s2 - 4*r2/(s2*s2)) * std::exp(-r2/s2);
    }
    out[i] = s;
  }
}
template <class Real_t> void many_u(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double s = 0;
    for (auto& g : MG) {
      double d0 = x[3*i] - g[0], d1 = x[3*i+1] - g[1], d2 = x[3*i+2] - g[2];
      double r2 = d0*d0 + d1*d1 + d2*d2, s2 = g[3]*g[3];
      if (r2 < 40*s2) s += g[4] * std::exp(-r2/s2);
    }
    out[i] = s;
  }
}

// the papers' problem: u = exp(-160 |x - c|^2), c the centre of the unit cube
template <class Real_t> void pap_f(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double d0 = x[3*i] - 0.5, d1 = x[3*i+1] - 0.5, d2 = x[3*i+2] - 0.5, r2 = d0*d0 + d1*d1 + d2*d2;
    out[i] = -(4*160.0*160.0*r2 - 6*160.0) * std::exp(-160*r2);
  }
}
template <class Real_t> void pap_u(const Real_t* x, int n, Real_t* out) {
  for (int i = 0; i < n; i++) {
    double d0 = x[3*i] - 0.5, d1 = x[3*i+1] - 0.5, d2 = x[3*i+2] - 0.5;
    out[i] = std::exp(-160*(d0*d0 + d1*d1 + d2*d2));
  }
}

template <class Real_t>
void run(int test, int m, int q, int depth, int lmin, Real_t tol, int reps, const sctl::Comm& comm) {
  typedef pvfmm::FMM_Node<pvfmm::Cheb_Node<Real_t>> FMMNode_t;
  typedef pvfmm::FMM_Cheb<FMMNode_t> FMM_Mat_t;
  typedef pvfmm::FMM_Tree<FMM_Mat_t> FMM_Tree_t;
  void (*fin)(const Real_t*, int, Real_t*) = test == 1 ? lap_f<Real_t> : test == 2 ? sto_f<Real_t> : test == 3 ? pap_f<Real_t> : many_f<Real_t>;
  void (*fu)(const Real_t*, int, Real_t*) = test == 1 ? lap_u<Real_t> : test == 2 ? sto_u<Real_t> : test == 3 ? pap_u<Real_t> : many_u<Real_t>;
  const pvfmm::Kernel<Real_t>* ker = test == 2 ? &pvfmm::StokesKernel<Real_t>::velocity()
                                               : &pvfmm::LaplaceKernel<Real_t>::potential();
  const int dof = ker->ker_dim[0];

  typename FMMNode_t::NodeData td;
  td.dim = PVFMM_COORD_DIM; td.max_depth = depth; td.cheb_deg = q;
  td.input_fn = fin; td.data_dof = dof; td.tol = tol;
  // a uniform tree of level lmin to start from, as fmm_cheb.cpp does with -unif 1 -M 1
  size_t N0 = (size_t)1 << (3*lmin);
  td.pt_coord = point_distrib<Real_t>(UnifGrid, N0, comm);
  td.max_pts = 1;

  double t0 = omp_get_wtime();
  FMM_Mat_t* fmm_mat = new FMM_Mat_t;
  fmm_mat->Initialize(m, q, comm, ker);
  double t_pre = omp_get_wtime() - t0;

  t0 = omp_get_wtime();
  {
    FMM_Tree_t* tree = new FMM_Tree_t(comm);
    tree->Initialize(&td);
    tree->InitFMM_Tree(true, pvfmm::FreeSpace);
    std::vector<Real_t> pc;
    for (sctl::Iterator<FMMNode_t> n = tree->PreorderFirst(); n != sctl::NullIterator<FMMNode_t>(); n = tree->PreorderNxt(n))
      if (n->IsLeaf() && !n->IsGhost()) {
        Real_t* c = n->Coord(); Real_t s = (Real_t)std::pow(0.5, n->Depth() + 1);
        pc.push_back(c[0] + s); pc.push_back(c[1] + s); pc.push_back(c[2] + s);
      }
    delete tree;
    td.pt_coord = pc; td.max_pts = 1;
  }
  FMM_Tree_t* tree = new FMM_Tree_t(comm);
  tree->Initialize(&td);
  tree->InitFMM_Tree(false, pvfmm::FreeSpace);
  double t_tree = omp_get_wtime() - t0;

  t0 = omp_get_wtime();
  tree->SetupFMM(fmm_mat);
  double t_setup = omp_get_wtime() - t0;
  t0 = omp_get_wtime();
  tree->RunFMM();
  double t_first = omp_get_wtime() - t0;
  double t_run = 1e30;
  for (int k = 0; k < reps; k++) {
    t0 = omp_get_wtime();
    tree->ClearFMMData();
    tree->RunFMM();
    t_run = std::min(t_run, omp_get_wtime() - t0);
  }
  tree->Copy_FMMOutput();

  std::vector<FMMNode_t*> leaves;
  int lmax = 0;
  for (sctl::Iterator<FMMNode_t> n = tree->PreorderFirst(); n != sctl::NullIterator<FMMNode_t>(); n = tree->PreorderNxt(n))
    if (n->IsLeaf() && !n->IsGhost()) { leaves.push_back(&n[0]); lmax = std::max(lmax, (int)n->Depth()); }
  std::vector<Real_t> nds = pvfmm::cheb_nodes<Real_t>(q + 1, 1);
  for (auto& v : nds) v = 2*v - 1;
  std::vector<Real_t> pts = pvfmm::cheb_nodes<Real_t>(q + 1, PVFMM_COORD_DIM);
  const int np = pts.size() / 3, odof = ker->ker_dim[1];
  double emax = 0, umax = 0;
  #pragma omp parallel for reduction(max: emax, umax)
  for (size_t i = 0; i < leaves.size(); i++) {
    sctl::Vector<Real_t> out;
    pvfmm::cheb_eval(leaves[i]->ChebData(), q, nds, nds, nds, out);
    Real_t* c = leaves[i]->Coord(); Real_t s = (Real_t)std::pow(2.0, -(int)leaves[i]->Depth());
    for (int j = 0; j < np; j++) {
      Real_t x[3] = {c[0] + s*pts[3*j], c[1] + s*pts[3*j+1], c[2] + s*pts[3*j+2]}, ue[3];
      fu(x, 1, ue);
      for (int a = 0; a < odof; a++) {
        emax = std::max(emax, (double)std::abs(out[np*a + j] - ue[a]));
        umax = std::max(umax, (double)std::abs(ue[a]));
      }
    }
  }
  const size_t ncoef = (size_t)(q + 1)*(q + 2)*(q + 3)/6;
  printf("pvfmm %s q %2d m %2d tol %.1e threads %2d | leaves %7zu depth %2d unknowns %9zu points %9zu | "
         "precomp %.3f tree %.3f setup %.3f first %.4f run %.4f | max|u| %.4g err %.3e rel %.3e\n",
         test == 1 ? "laplace" : test == 2 ? "stokes " : test == 3 ? "paper  " : "many   ", q, m, (double)tol, omp_get_max_threads(), leaves.size(), lmax,
         leaves.size()*ncoef*dof, leaves.size()*np*dof, t_pre, t_tree, t_setup, t_first, t_run, umax, emax, emax/umax);
  delete tree;
  delete fmm_mat;
}

int main(int argc, char** argv) {
  sctl::Comm::MPI_Init(&argc, &argv);
  sctl::Comm comm = sctl::Comm::World();
  commandline_option_start(argc, argv);
  int test = atoi(commandline_option(argc, argv, "-test", "1", false, "-test 1|2|3|4 : two Gaussians | Stokes flow | the papers' Gaussian | the Gaussians of -g"));
  int m = atoi(commandline_option(argc, argv, "-m", "10", false, "-m : multipole order"));
  int q = atoi(commandline_option(argc, argv, "-q", "8", false, "-q : Chebyshev degree"));
  int d = atoi(commandline_option(argc, argv, "-d", "15", false, "-d : maximum depth"));
  int l = atoi(commandline_option(argc, argv, "-l", "3", false, "-l : initial uniform level"));
  double tol = strtod(commandline_option(argc, argv, "-tol", "1e-3", false, "-tol : refinement tolerance"), NULL);
  int reps = atoi(commandline_option(argc, argv, "-reps", "3", false, "-reps : timed repetitions"));
  const char* gfile = commandline_option(argc, argv, "-g", "", false, "-g : file of Gaussians (-test 4)");
  commandline_option_end(argc, argv);
  if (test == 4) {
    std::ifstream in(gfile);
    std::array<double, 5> g;
    while (in >> g[0] >> g[1] >> g[2] >> g[3] >> g[4]) MG.push_back(g);
    if (MG.empty()) { std::cerr << "no Gaussians read from -g " << gfile << "\n"; return 1; }
  }
  run<double>(test, m, q, d, l, tol, reps, comm);
  sctl::Comm::MPI_Finalize();
  return 0;
}
