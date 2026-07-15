#include "sip_qdldl.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int x_dim = 2;
constexpr int y_dim = 1;
constexpr int z_dim = 1;
constexpr int kkt_dim = x_dim + y_dim + z_dim;
constexpr int kkt_nnz = 8;
constexpr int kkt_l_nnz = 6;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void initialize_model(sip_qdldl::ModelCallbackOutput &model) {
  model.reserve(x_dim, z_dim, y_dim, 2, 2, 1, true, true);

  auto &hessian = model.upper_hessian_lagrangian;
  hessian.rows = x_dim;
  hessian.cols = x_dim;
  hessian.is_transposed = false;
  hessian.indptr[0] = 0;
  hessian.indptr[1] = 1;
  hessian.indptr[2] = 2;
  hessian.ind[0] = 0;
  hessian.ind[1] = 0;
  hessian.data[0] = 4.0;
  hessian.data[1] = 1.0;

  auto &jacobian_c = model.jacobian_c;
  jacobian_c.rows = x_dim;
  jacobian_c.cols = y_dim;
  jacobian_c.is_transposed = true;
  jacobian_c.indptr[0] = 0;
  jacobian_c.indptr[1] = 2;
  jacobian_c.ind[0] = 0;
  jacobian_c.ind[1] = 1;
  jacobian_c.data[0] = 2.0;
  jacobian_c.data[1] = -1.0;

  auto &jacobian_g = model.jacobian_g;
  jacobian_g.rows = x_dim;
  jacobian_g.cols = z_dim;
  jacobian_g.is_transposed = true;
  jacobian_g.indptr[0] = 0;
  jacobian_g.indptr[1] = 1;
  jacobian_g.ind[0] = 1;
  jacobian_g.data[0] = 3.0;
}

void check_factor_and_solve(sip_qdldl::CallbackProvider &provider,
                            const double r1, const double r2, const double r3,
                            const double w,
                            const double factorization_regularization,
                            const char *factorization_error) {
  require(provider.factor(&w, r1, &r2, &r3, factorization_regularization),
          factorization_error);

  const std::array rhs{1.0, -2.0, 3.0, -4.0};
  std::array<double, kkt_dim> solution{};
  provider.solve(rhs.data(), solution.data());

  std::array<double, x_dim> result_x{};
  std::array<double, y_dim> result_y{};
  std::array<double, z_dim> result_z{};
  provider.add_Kx_to_y(&w, r1, &r2, &r3, solution.data(),
                       solution.data() + x_dim, solution.data() + x_dim + y_dim,
                       result_x.data(), result_y.data(), result_z.data());
  for (int i = 0; i < x_dim; ++i) {
    result_x[i] += factorization_regularization * solution[i];
  }
  for (int i = 0; i < y_dim; ++i) {
    result_y[i] -= factorization_regularization * solution[x_dim + i];
  }
  for (int i = 0; i < z_dim; ++i) {
    result_z[i] -= factorization_regularization * solution[x_dim + y_dim + i];
  }

  const std::array result{result_x[0], result_x[1], result_y[0], result_z[0]};
  for (int i = 0; i < kkt_dim; ++i) {
    require(std::fabs(result[i] - rhs[i]) < 1e-9,
            "factorization produced an inaccurate solution");
  }
}

void run_case(bool permuted, bool use_mem_assign) {
  sip_qdldl::ModelCallbackOutput model;
  initialize_model(model);

  sip_qdldl::Workspace workspace;
  std::vector<unsigned char> memory;
  if (use_mem_assign) {
    memory.resize(sip_qdldl::Workspace::num_bytes(kkt_dim, kkt_nnz, kkt_l_nnz));
    require(workspace.mem_assign(kkt_dim, kkt_nnz, kkt_l_nnz, memory.data()) ==
                static_cast<int>(memory.size()),
            "Workspace::num_bytes does not match Workspace::mem_assign");
  } else {
    workspace.reserve(kkt_dim, kkt_nnz, kkt_l_nnz);
  }

  constexpr std::array permutation{2, 0, 3, 1};
  constexpr std::array<std::uint8_t, z_dim> eliminate_singletons{1};
  const sip_qdldl::Settings settings{
      .permute_kkt_system = permuted,
      .kkt_pinv = permuted ? permutation.data() : nullptr,
      .eliminate_singleton_inequality_rows = eliminate_singletons.data(),
  };
  sip_qdldl::CallbackProvider provider(settings, model, workspace);

  // The first factorization establishes the symbolic structure, including a
  // regularization diagonal missing from the supplied Hessian pattern.
  check_factor_and_solve(provider, 1.0, 0.5, 0.75, 1.25, 0.0,
                         permuted ? "initial permuted factorization failed"
                                  : "initial unpermuted factorization failed");

  // Change every matrix block numerically, including setting an existing
  // Hessian entry to zero, while preserving the symbolic pattern.
  model.upper_hessian_lagrangian.data[0] = 6.0;
  model.upper_hessian_lagrangian.data[1] = 0.0;
  model.jacobian_c.data[0] = 0.5;
  model.jacobian_g.data[0] = 4.0;
  check_factor_and_solve(provider, 0.25, 2.0, 1.5, 0.25, 0.125,
                         permuted ? "cached permuted factorization failed"
                                  : "cached unpermuted factorization failed");

  const sip_qdldl::Settings retained_settings{
      .permute_kkt_system = permuted,
      .kkt_pinv = permuted ? permutation.data() : nullptr,
      .eliminate_singleton_inequality_rows = eliminate_singletons.data(),
  };
  sip_qdldl::CallbackProvider retained_provider(retained_settings, model,
                                                workspace);
  check_factor_and_solve(retained_provider, 0.25, 2.0, 1.5, 0.25, 0.125,
                         permuted ? "retained permuted factorization failed"
                                  : "retained unpermuted factorization failed");

  // Invalid marked rows fail instead of changing the symbolic factor pattern.
  constexpr double invalid_w = -1.5;
  constexpr double r2 = 2.0;
  constexpr double r3 = 1.5;
  require(!provider.factor(&invalid_w, 0.25, &r2, &r3, 0.0),
          "invalid marked singleton factorization succeeded");

  if (!use_mem_assign) {
    workspace.free();
  }
  model.free();
}

void check_odd_dimension_memory_alignment() {
  constexpr int dim = 3;
  constexpr int nnz = 5;

  std::vector<unsigned char> sparse_memory(
      sip_qdldl::SparseMatrix::num_bytes(dim, nnz));
  sip_qdldl::SparseMatrix sparse;
  require(sparse.mem_assign(dim, nnz, sparse_memory.data()) ==
              static_cast<int>(sparse_memory.size()),
          "SparseMatrix::num_bytes does not match mem_assign");
  require(reinterpret_cast<std::uintptr_t>(sparse.data) % alignof(double) == 0,
          "SparseMatrix data is misaligned");

  std::vector<unsigned char> qdldl_memory(
      sip_qdldl::QDLDLWorkspace::num_bytes(dim, nnz));
  sip_qdldl::QDLDLWorkspace qdldl;
  require(qdldl.mem_assign(dim, nnz, qdldl_memory.data()) ==
              static_cast<int>(qdldl_memory.size()),
          "QDLDLWorkspace::num_bytes does not match mem_assign");
  require(reinterpret_cast<std::uintptr_t>(qdldl.fwork) % alignof(double) == 0,
          "QDLDL fwork is misaligned");
  require(reinterpret_cast<std::uintptr_t>(qdldl.Lx) % alignof(double) == 0,
          "QDLDL Lx is misaligned");
  require(reinterpret_cast<std::uintptr_t>(qdldl.D) % alignof(double) == 0,
          "QDLDL D is misaligned");

  std::vector<unsigned char> workspace_memory(
      sip_qdldl::Workspace::num_bytes(dim, nnz, nnz));
  sip_qdldl::Workspace workspace;
  require(workspace.mem_assign(dim, nnz, nnz, workspace_memory.data()) ==
              static_cast<int>(workspace_memory.size()),
          "Workspace::num_bytes does not match mem_assign for odd dimensions");
  require(reinterpret_cast<std::uintptr_t>(workspace.kkt_workspace.lhs.data) %
                  alignof(double) ==
              0,
          "KKT LHS data is misaligned");
  require(reinterpret_cast<std::uintptr_t>(
              workspace.kkt_workspace.permuted_lhs.data) %
                  alignof(double) ==
              0,
          "permuted KKT LHS data is misaligned");
  require(reinterpret_cast<std::uintptr_t>(workspace.qdldl_workspace.Lx) %
                  alignof(double) ==
              0,
          "nested QDLDL Lx is misaligned");
}

void check_retained_inequality_row() {
  constexpr int retained_x_dim = 2;
  constexpr int retained_z_dim = 1;
  constexpr int retained_kkt_dim = retained_x_dim + retained_z_dim;
  constexpr int retained_kkt_nnz = 5;
  constexpr int retained_kkt_l_nnz = 3;

  sip_qdldl::ModelCallbackOutput model;
  model.reserve(retained_x_dim, retained_z_dim, 0, 2, 0, 2, true, true);

  auto &hessian = model.upper_hessian_lagrangian;
  hessian.rows = retained_x_dim;
  hessian.cols = retained_x_dim;
  hessian.is_transposed = false;
  hessian.indptr[0] = 0;
  hessian.indptr[1] = 1;
  hessian.indptr[2] = 2;
  hessian.ind[0] = 0;
  hessian.ind[1] = 1;
  hessian.data[0] = 4.0;
  hessian.data[1] = 5.0;

  auto &jacobian_c = model.jacobian_c;
  jacobian_c.rows = retained_x_dim;
  jacobian_c.cols = 0;
  jacobian_c.is_transposed = true;
  jacobian_c.indptr[0] = 0;

  auto &jacobian_g = model.jacobian_g;
  jacobian_g.rows = retained_x_dim;
  jacobian_g.cols = retained_z_dim;
  jacobian_g.is_transposed = true;
  jacobian_g.indptr[0] = 0;
  jacobian_g.indptr[1] = 2;
  jacobian_g.ind[0] = 0;
  jacobian_g.ind[1] = 1;
  jacobian_g.data[0] = 1.0;
  jacobian_g.data[1] = 2.0;

  sip_qdldl::Workspace workspace;
  workspace.reserve(retained_kkt_dim, retained_kkt_nnz, retained_kkt_l_nnz);
  const sip_qdldl::Settings settings{};
  sip_qdldl::CallbackProvider provider(settings, model, workspace);

  constexpr double w = 1.25;
  constexpr double r1 = 0.2;
  constexpr double r3 = 0.3;
  constexpr double factorization_regularization = 0.125;
  require(provider.factor(&w, r1, nullptr, &r3, factorization_regularization),
          "retained inequality factorization failed");

  const std::array rhs{1.0, -2.0, 3.0};
  std::array<double, retained_kkt_dim> solution{};
  provider.solve(rhs.data(), solution.data());

  std::array<double, retained_x_dim> result_x{};
  std::array<double, retained_z_dim> result_z{};
  provider.add_Kx_to_y(&w, r1, nullptr, &r3, solution.data(), nullptr,
                       solution.data() + retained_x_dim, result_x.data(),
                       nullptr, result_z.data());
  for (int i = 0; i < retained_x_dim; ++i) {
    result_x[i] += factorization_regularization * solution[i];
  }
  result_z[0] -= factorization_regularization * solution[retained_x_dim];
  require(std::fabs(result_x[0] - rhs[0]) < 1e-9,
          "retained inequality solve has an inaccurate first primal row");
  require(std::fabs(result_x[1] - rhs[1]) < 1e-9,
          "retained inequality solve has an inaccurate second primal row");
  require(std::fabs(result_z[0] - rhs[2]) < 1e-9,
          "retained inequality solve has an inaccurate inequality row");

  constexpr std::array<std::uint8_t, retained_z_dim> eliminate_singletons{1};
  const sip_qdldl::Settings invalid_settings{
      .eliminate_singleton_inequality_rows = eliminate_singletons.data(),
  };
  sip_qdldl::CallbackProvider invalid_provider(invalid_settings, model,
                                               workspace);
  require(!invalid_provider.factor(&w, r1, nullptr, &r3, 0.0),
          "marked non-singleton inequality factorization succeeded");

  workspace.free();
  model.free();
}

void check_eliminated_inequality_row() {
  constexpr int local_x_dim = 1;
  constexpr int local_z_dim = 1;
  constexpr int local_kkt_dim = local_x_dim + local_z_dim;

  sip_qdldl::ModelCallbackOutput model;
  model.reserve(local_x_dim, local_z_dim, 0, 1, 0, 1, true, true);

  auto &hessian = model.upper_hessian_lagrangian;
  hessian.rows = local_x_dim;
  hessian.cols = local_x_dim;
  hessian.is_transposed = false;
  hessian.indptr[0] = 0;
  hessian.indptr[1] = 1;
  hessian.ind[0] = 0;
  hessian.data[0] = 4.0;

  auto &jacobian_c = model.jacobian_c;
  jacobian_c.rows = local_x_dim;
  jacobian_c.cols = 0;
  jacobian_c.is_transposed = true;
  jacobian_c.indptr[0] = 0;

  auto &jacobian_g = model.jacobian_g;
  jacobian_g.rows = local_x_dim;
  jacobian_g.cols = local_z_dim;
  jacobian_g.is_transposed = true;
  jacobian_g.indptr[0] = 0;
  jacobian_g.indptr[1] = 1;
  jacobian_g.ind[0] = 0;
  jacobian_g.data[0] = 3.0;

  sip_qdldl::Workspace workspace;
  workspace.reserve(local_kkt_dim, 3, 1);
  constexpr std::array<std::uint8_t, local_z_dim> eliminate_singletons{1};
  const sip_qdldl::Settings settings{
      .eliminate_singleton_inequality_rows = eliminate_singletons.data(),
  };
  sip_qdldl::CallbackProvider provider(settings, model, workspace);

  constexpr double w = 1.25;
  constexpr double r1 = 0.2;
  constexpr double r3 = 0.3;
  constexpr double factorization_regularization = 0.125;
  require(provider.factor(&w, r1, nullptr, &r3, factorization_regularization),
          "eliminated inequality factorization failed");

  constexpr std::array rhs{1.0, 3.0};
  std::array<double, local_kkt_dim> solution{};
  provider.solve(rhs.data(), solution.data());

  std::array<double, local_x_dim> result_x{};
  std::array<double, local_z_dim> result_z{};
  provider.add_Kx_to_y(&w, r1, nullptr, &r3, solution.data(), nullptr,
                       solution.data() + local_x_dim, result_x.data(), nullptr,
                       result_z.data());
  result_x[0] += factorization_regularization * solution[0];
  require(std::fabs(result_x[0] - rhs[0]) < 1e-9,
          "eliminated inequality solve has an inaccurate primal row");
  require(std::fabs(result_z[0] - rhs[1]) < 1e-9,
          "eliminated inequality solve has an inaccurate inequality row");

  workspace.free();
  model.free();
}

void check_compensated_constraint_product() {
  constexpr int local_x_dim = 3;
  constexpr int local_y_dim = 1;

  sip_qdldl::ModelCallbackOutput model;
  model.reserve(local_x_dim, 0, local_y_dim, 0, 3, 0, true, true);

  auto &jacobian_c = model.jacobian_c;
  jacobian_c.rows = local_x_dim;
  jacobian_c.cols = local_y_dim;
  jacobian_c.is_transposed = true;
  jacobian_c.indptr[0] = 0;
  jacobian_c.indptr[1] = 3;
  jacobian_c.ind[0] = 0;
  jacobian_c.ind[1] = 1;
  jacobian_c.ind[2] = 2;
  jacobian_c.data[0] = 1e16;
  jacobian_c.data[1] = 1.0;
  jacobian_c.data[2] = -1e16;

  sip_qdldl::Workspace workspace;
  const sip_qdldl::Settings settings{};
  sip_qdldl::CallbackProvider provider(settings, model, workspace);

  constexpr std::array x{1.0, 1.0, 1.0};
  std::array<double, local_y_dim> result{};
  provider.add_Cx_to_y(x.data(), result.data());
  require(result[0] == 1.0,
          "constraint product lost a representable cancellation residual");

  model.free();
}

} // namespace

int main() {
  try {
    run_case(false, false);
    run_case(true, false);
    run_case(false, true);
    run_case(true, true);
    check_odd_dimension_memory_alignment();
    check_retained_inequality_row();
    check_eliminated_inequality_row();
    check_compensated_constraint_product();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
