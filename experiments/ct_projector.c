/* Parallel-beam projection and back-projection of many slices that share one geometry (pixel-driven, linear).
 * img: (pixels, S), sino: (angles, det, S); S slices are handled together so that the inner loop is a vector.
 * cc -O3 -march=native -ffast-math -fopenmp -shared -fPIC ct_projector.c -o ct_projector.so -lm            */
#include <math.h>
#include <omp.h>
void project(const float *img, const float *px, const float *py, long P, long A, long D, long S, float *sino) {
#pragma omp parallel for schedule(static)
  for (long a = 0; a < A; a++) {
    const double t = M_PI * a / A;
    const float c = cos(t), s = sin(t), mid = 0.5f * (D - 1);
    float *row = sino + a * D * S;
    for (long i = 0; i < D * S; i++) row[i] = 0;
    for (long p = 0; p < P; p++) {
      const float u = px[p] * c + py[p] * s + mid;
      const long k = (long)u;
      const float w = u - k, *v = img + p * S;
      float *r = row + k * S;
#pragma omp simd
      for (long j = 0; j < S; j++) { r[j] += (1 - w) * v[j]; r[j + S] += w * v[j]; }
    }
  }
}
void backproject(const float *sino, const float *px, const float *py, long P, long A, long D, long S, float *img) {
#pragma omp parallel for schedule(static)
  for (long b = 0; b < (P + 255) / 256; b++) {
    const long p0 = b * 256, p1 = p0 + 256 < P ? p0 + 256 : P;
    for (long i = p0 * S; i < p1 * S; i++) img[i] = 0;
    for (long a = 0; a < A; a++) {
      const double t = M_PI * a / A;
      const float c = cos(t), s = sin(t), mid = 0.5f * (D - 1);
      const float *row = sino + a * D * S;
      for (long p = p0; p < p1; p++) {
        const float u = px[p] * c + py[p] * s + mid;
        const long k = (long)u;
        const float w = u - k, *r = row + k * S;
        float *v = img + p * S;
#pragma omp simd
        for (long j = 0; j < S; j++) v[j] += (1 - w) * r[j] + w * r[j + S];
      }
    }
    for (long i = p0 * S; i < p1 * S; i++) img[i] *= M_PI / A;
  }
}
