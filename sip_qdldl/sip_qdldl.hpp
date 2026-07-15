#pragma once

#include "sparse.hpp"

#include <cstdint>

namespace sip_qdldl {

struct Settings {
  // Whether to apply a permutation to the KKT system to reduce fill-in.
  bool permute_kkt_system = false;
  // A permutation for reducing fill-in in the KKT system.
  const int *kkt_pinv{nullptr};
  // Optional per-inequality mask selecting constant singleton rows to
  // eliminate before factorization. Marked rows must remain singleton.
  const std::uint8_t *eliminate_singleton_inequality_rows{nullptr};
};

struct QDLDLWorkspace {
  // Elimination tree workspace.
  int *etree; // Required size: kkt_dim
  int *Lnz;   // Required size: kkt_dim

  // Factorization workspace.
  int *iwork;           // Required size: 3 * kkt_dim
  unsigned char *bwork; // Required size: kkt_dim
  double *fwork;        // Required size: kkt_dim

  // Factorization output storage.
  int *Lp;      // Required size: kkt_dim + 1
  int *Li;      // Required size: kkt_L_nnz
  double *Lx;   // Required size: kkt_L_nnz
  double *D;    // Required size: kkt_dim
  double *Dinv; // Required size: kkt_dim

  // Solve workspace.
  double *x; // Required size: kkt_dim

  // To dynamically allocate the required memory.
  void reserve(int kkt_dim, int kkt_L_nnz);
  void free();

  // For using pre-allocated (possibly statically allocated) memory.
  auto mem_assign(int kkt_dim, int kkt_L_nnz, unsigned char *mem_ptr) -> int;

  // For knowing how much memory to pre-allocate.
  static constexpr auto num_bytes(int kkt_dim, int kkt_L_nnz) -> int {
    int out = 5 * kkt_dim * sizeof(int) + kkt_dim * sizeof(unsigned char);
    out = align_memory_offset(out, alignof(double));
    out += kkt_dim * sizeof(double);
    out += (kkt_dim + 1 + kkt_L_nnz) * sizeof(int);
    out = align_memory_offset(out, alignof(double));
    out += (3 * kkt_dim + kkt_L_nnz) * sizeof(double);
    return out;
  }
};

struct KKTWorkspace {
  // The LHS of the (potentially reduced/eliminated) KKT system.
  SparseMatrix lhs;
  // The permuted LHS (to avoid fill-in).
  SparseMatrix permuted_lhs;

  // To dynamically allocate the required memory.
  void reserve(int kkt_dim, int kkt_nnz);
  void free();

  // For using pre-allocated (possibly statically allocated) memory.
  auto mem_assign(int kkt_dim, int kkt_nnz, unsigned char *mem_ptr) -> int;

  // For knowing how much memory to pre-allocate.
  static constexpr auto num_bytes(int kkt_dim, int kkt_nnz) -> int {
    return SparseMatrix::num_bytes(kkt_dim, kkt_nnz) +
           SparseMatrix::num_bytes(kkt_dim, kkt_nnz);
  }
};

// This data structure is used to avoid doing dynamic memory allocation inside
// of the solver, as well as avoiding excessive templating in the solver code.
struct Workspace {
  // Storage of the LHS and RHS of the KKT system.
  KKTWorkspace kkt_workspace;
  // The workspace of the QDLDL solver.
  QDLDLWorkspace qdldl_workspace;
  // Stores the permutation workspace.
  int *permutation_workspace;
  // Maps entries of the unpermuted KKT matrix to the permuted matrix.
  int *permuted_lhs_data_indices;
  // Scratch storage used to form and solve the singleton Schur complement.
  double *singleton_schur_workspace;
  // Stores the singleton coefficients and their target KKT diagonals.
  double *singleton_coefficients;
  double *singleton_diagonals;

  // To dynamically allocate the required memory.
  void reserve(int kkt_dim, int z_dim, int kkt_nnz, int kkt_L_nnz);
  void free();

  // For using pre-allocated (possibly statically allocated) memory.
  auto mem_assign(int kkt_dim, int z_dim, int kkt_nnz, int kkt_L_nnz,
                  unsigned char *mem_ptr) -> int;

  // For knowing how much memory to pre-allocate.
  static constexpr auto num_bytes(int kkt_dim, int z_dim, int kkt_nnz,
                                  int kkt_L_nnz) -> int {
    int out = KKTWorkspace::num_bytes(kkt_dim, kkt_nnz) +
              QDLDLWorkspace::num_bytes(kkt_dim, kkt_L_nnz) +
              (kkt_dim + kkt_nnz) * sizeof(int);
    out = align_memory_offset(out, alignof(double));
    out += (kkt_dim + 2 * z_dim) * sizeof(double);
    return out;
  }
};

struct ModelCallbackOutput {
  // NOTE: all sparse matrices should be represented in CSC format.

  // The objective and its first derivative.
  double f;
  double *gradient_f;

  // The Hessian of the Lagrangian.
  // NOTE:
  // 1. Only the upper triangle should be filled in upper_hessian_lagrangian.
  // 2. upper_hessian_lagrangian should be a positive definite approximation.
  // 3. An positive definite approximation of the Hessian of f is often used.
  SparseMatrix upper_hessian_lagrangian;

  // The equality constraints and their first derivative.
  double *c;
  SparseMatrix jacobian_c;

  // The inequality constraints and their first derivative.
  double *g;
  SparseMatrix jacobian_g;

  // To dynamically allocate the required memory.
  void reserve(int x_dim, int s_dim, int y_dim,
               int upper_hessian_lagrangian_nnz, int jacobian_c_nnz,
               int jacobian_g_nnz, bool is_jacobian_c_transposed,
               bool is_jacobian_g_transposed);
  void free();

  // For using pre-allocated (possibly statically allocated) memory.
  auto mem_assign(int x_dim, int s_dim, int y_dim,
                  int upper_hessian_lagrangian_nnz, int jacobian_c_nnz,
                  int jacobian_g_nnz, bool is_jacobian_c_transposed,
                  bool is_jacobian_g_transposed, unsigned char *mem_ptr) -> int;

  // For knowing how much memory to pre-allocate.
  static constexpr auto num_bytes(int x_dim, int s_dim, int y_dim,
                                  int upper_hessian_lagrangian_nnz,
                                  int jacobian_c_nnz, int jacobian_g_nnz,
                                  bool is_jacobian_c_transposed,
                                  bool is_jacobian_g_transposed) -> int {
    int out = (x_dim + s_dim + y_dim) * sizeof(double) +
              SparseMatrix::num_bytes(x_dim, upper_hessian_lagrangian_nnz);
    if (is_jacobian_c_transposed) {
      out += SparseMatrix::num_bytes(y_dim, jacobian_c_nnz);
    } else {
      out += SparseMatrix::num_bytes(x_dim, jacobian_c_nnz);
    }
    if (is_jacobian_g_transposed) {
      out += SparseMatrix::num_bytes(s_dim, jacobian_g_nnz);
    } else {
      out += SparseMatrix::num_bytes(x_dim, jacobian_g_nnz);
    }
    return out;
  }
};

// Provides the callbacks required by SIP, given a set of sparsity patterns.
class CallbackProvider {
public:
  CallbackProvider(const Settings &settings, ModelCallbackOutput &mco,
                   Workspace &workspace);

  // factorization_regularization stabilizes the factor without changing the
  // KKT system represented by add_Kx_to_y.
  bool factor(const double *w, const double r1, const double *r2,
              const double *r3, double factorization_regularization);
  void solve(const double *b, double *v);
  void add_Kx_to_y(const double *w, const double r1, const double *r2,
                   const double *r3, const double *x_x, const double *x_y,
                   const double *x_z, double *y_x, double *y_y, double *y_z);
  void add_Hx_to_y(const double *x, double *y);
  void add_Cx_to_y(const double *x, double *y);
  void add_CTx_to_y(const double *x, double *y);
  void add_Gx_to_y(const double *x, double *y);
  void add_GTx_to_y(const double *x, double *y);

private:
  // Builds the upper-triangle representation of the 3x3 KKT LHS:
  //  K = [[ H + r1 I_x       C.T           G.T      ]
  //       [     C        -diag(r2)          0       ]
  //       [     G             0       -W - diag(r3) ]]
  // Note that W is a diagonal matrix, r1 is a non-negative scalar, r2 has
  // length y_dim, and r3 has length z_dim.
  bool build_lhs(const double *w, const double r1, const double *r2,
                 const double *r3, double factorization_regularization);

  int get_x_dim() const;
  int get_y_dim() const;
  int get_z_dim() const;
  int get_kkt_dim() const;

  const Settings &settings_;
  ModelCallbackOutput &mco_;
  Workspace &workspace_;
  bool symbolic_factorization_initialized_ = false;
};

} // namespace sip_qdldl
