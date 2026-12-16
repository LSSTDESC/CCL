#include "ccl.h"
#include "ctest.h"
#include <math.h>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>

// Exercise the public Limber API with controlled quadrature nodes.
// Compile a private copy so interpolation counters never enter the library.
static int power_calls, distance_calls, kernel_calls, transfer_calls;
static double node_lk;
static ccl_cl_tracer_t *zero_tracer;
static int fail_power, zero_power, node_count, zero_base_kernel;

static double counted_power(ccl_f2d_t *psp, double lk, double a,
                            ccl_cosmology *cosmo, int *status) {
  (void)psp;
  (void)cosmo;
  #pragma omp atomic update
  power_calls++;
  if (fail_power)
    *status = CCL_ERROR_SPLINE;
  return zero_power ? 0 : exp(lk)*a*a;
}

static double counted_distance(ccl_cosmology *cosmo, double chi, int *status) {
  (void)cosmo;
  (void)status;
  #pragma omp atomic update
  distance_calls++;
  return 1/(1+chi);
}

static double counted_kernel(ccl_cl_tracer_t *tr, double chi, int *status) {
  (void)status;
  #pragma omp atomic update
  kernel_calls++;
  return tr == zero_tracer || (zero_base_kernel && chi <= 10.5) ? 0 : 1;
}

static double counted_transfer(ccl_cl_tracer_t *tr, double lk, double a,
                               int *status) {
  (void)tr;
  (void)lk;
  (void)status;
  #pragma omp atomic update
  transfer_calls++;
  return a;
}

static double counted_f_ell(ccl_cl_tracer_t *tr, double ell, int *status) {
  (void)tr;
  (void)ell;
  (void)status;
  return 1;
}

static int controlled_nodes_qagp(const gsl_function *f, double *pts, size_t npts,
                                 double epsabs, double epsrel, size_t limit,
                                 gsl_integration_workspace *workspace,
                                 double *result, double *error) {
  (void)pts;
  (void)npts;
  (void)epsabs;
  (void)epsrel;
  (void)limit;
  (void)workspace;
  *result = 0;
  for (int i = 0; i < node_count; i++)
    *result += f->function(node_lk + 0.2*i, f->params);
  *error = 0;
  return GSL_SUCCESS;
}

#define ccl_f2d_t_eval counted_power
#define ccl_scale_factor_of_chi counted_distance
#define ccl_cl_tracer_t_get_kernel counted_kernel
#define ccl_cl_tracer_t_get_transfer counted_transfer
#define ccl_cl_tracer_t_get_f_ell counted_f_ell
#define gsl_integration_qagp controlled_nodes_qagp
#define ccl_angular_cls_limber tested_angular_cls_limber
#define ccl_angular_cls_nonlimber tested_angular_cls_nonlimber
#define ccl_angular_cl_covariance tested_angular_cl_covariance
#include "../src/ccl_cls.c"
#undef ccl_f2d_t_eval
#undef ccl_scale_factor_of_chi
#undef ccl_cl_tracer_t_get_kernel
#undef ccl_cl_tracer_t_get_transfer
#undef ccl_cl_tracer_t_get_f_ell
#undef gsl_integration_qagp
#undef ccl_angular_cls_limber
#undef ccl_angular_cls_nonlimber
#undef ccl_angular_cl_covariance

CTEST_DATA(cls) {
  ccl_cosmology cosmo;
  ccl_cl_tracer_t density, rsd, derivative;
  ccl_cl_tracer_t *components1[2], *components2[2];
  ccl_cl_tracer_collection_t first, second;
  ccl_f2d_t power;
};

CTEST_SETUP(cls) {
  power_calls = distance_calls = kernel_calls = transfer_calls = 0;
  node_lk = 0;
  zero_tracer = NULL;
  fail_power = zero_power = 0;
  zero_base_kernel = 0;
  node_count = 1;
  data->cosmo = (ccl_cosmology){0};
  data->cosmo.computed_distances = 1;
  data->cosmo.gsl_params.N_ITERATION = 100;
  data->cosmo.gsl_params.INTEGRATION_LIMBER_QAGP_NPANELS = 4;
  data->cosmo.spline_params.K_MIN = 1e-5;
  data->cosmo.spline_params.K_MAX = 1e3;
  data->density = (ccl_cl_tracer_t){.chi_min = 1, .chi_max = 10};
  data->rsd = data->density;
  data->rsd.der_bessel = 2;
  data->derivative = data->density;
  data->derivative.der_bessel = 1;
  data->components1[0] = &data->density;
  data->components1[1] = &data->rsd;
  data->components2[0] = &data->density;
  data->components2[1] = &data->derivative;
  data->first = (ccl_cl_tracer_collection_t){
    .n_tracers = 2, .ts = data->components1};
  data->second = (ccl_cl_tracer_collection_t){
    .n_tracers = 2, .ts = data->components2};
}

static void evaluate_qagp_cls(struct CTEST_IMPL_DATA_SNAME(cls) *data,
                              int n_ell, double *ell, double *result,
                              int *status) {
  tested_angular_cls_limber(&data->cosmo, &data->first, &data->second,
                           &data->power, n_ell, ell, result,
                           ccl_integration_qagp, status);
}

CTEST2(cls, rsd_reuses_power_and_distance) {
  int status = 0;
  double ell = 10, result;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_TRUE(isfinite(result));
  ASSERT_EQUAL(2, power_calls);
  ASSERT_EQUAL(2, distance_calls);
  ASSERT_EQUAL(6, kernel_calls);
  ASSERT_EQUAL(6, transfer_calls);
}

CTEST2(cls, autocorrelation_reuses_distinct_wrappers) {
  int status = 0;
  double ell = 10, result;
  data->components2[1] = &data->rsd;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(3, kernel_calls);
  ASSERT_EQUAL(3, transfer_calls);
  ASSERT_EQUAL(2, power_calls);
  ASSERT_EQUAL(2, distance_calls);
}

CTEST2(cls, separately_allocated_tracers_are_not_autocorrelations) {
  int status = 0;
  double ell = 10, result;
  data->derivative = data->rsd;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(6, transfer_calls);
  ASSERT_EQUAL(2, power_calls);
}

CTEST2(cls, different_component_order_is_not_reused) {
  int status = 0;
  double ell = 10, result;
  data->components2[0] = &data->rsd;
  data->components2[1] = &data->density;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(6, transfer_calls);
}

CTEST2(cls, different_component_counts_are_not_reused) {
  int status = 0;
  double ell = 10, result;
  data->second.n_tracers = 1;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(4, transfer_calls);
}

CTEST2(cls, density_only_does_not_evaluate_shifted_values) {
  int status = 0;
  double ell = 10, result;
  data->first.n_tracers = data->second.n_tracers = 1;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(1, power_calls);
  ASSERT_EQUAL(1, distance_calls);
  ASSERT_EQUAL(1, transfer_calls);
}

CTEST2(cls, zero_first_transfer_keeps_power_lazy) {
  int status = 0;
  double ell = 10, result;
  data->first.n_tracers = 1;
  zero_tracer = &data->density;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(0, power_calls);
  ASSERT_EQUAL(1, distance_calls);
  ASSERT_DBL_NEAR(0, result);
}

CTEST2(cls, values_are_not_cached_between_nodes_or_multipoles) {
  int status = 0;
  double ell = 10, first, second, third;
  evaluate_qagp_cls(data, 1, &ell, &first, &status);
  node_lk = 0.2;
  evaluate_qagp_cls(data, 1, &ell, &second, &status);
  ell = 20;
  evaluate_qagp_cls(data, 1, &ell, &third, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(6, power_calls);
  ASSERT_EQUAL(6, distance_calls);
  ASSERT_TRUE(first != second);
  ASSERT_TRUE(second != third);

  power_calls = distance_calls = 0;
  node_count = 2;
  double ells[] = {10, 20}, results[2];
  evaluate_qagp_cls(data, 2, ells, results, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_EQUAL(8, power_calls);
  ASSERT_EQUAL(8, distance_calls);
}

CTEST2(cls, zero_base_kernel_keeps_shifted_rsd_contribution) {
  int status = 0;
  double ell = 10, result;
  zero_base_kernel = 1;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(0, status);
  ASSERT_TRUE(isfinite(result));
  ASSERT_TRUE(result != 0);
  ASSERT_EQUAL(2, power_calls);
}

CTEST2(cls, interpolation_errors_are_propagated) {
  int status = 0;
  double ell = 10, result;
  fail_power = 1;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_EQUAL(CCL_ERROR_INTEG, status);
  ASSERT_TRUE(isnan(result));
}

CTEST2(cls, zero_power_preserves_nonfinite_rsd_ratio) {
  int status = 0;
  double ell = 10, result;
  zero_power = 1;
  evaluate_qagp_cls(data, 1, &ell, &result, &status);
  ASSERT_TRUE(isnan(result));
  ASSERT_EQUAL(2, power_calls);
}
