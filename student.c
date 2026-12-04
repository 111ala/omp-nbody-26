#include "student.h"
#include <math.h>
#include <omp.h>

/* Parallelize this implementation. You may add includes and helper functions. */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;

    double *px = malloc(nbodies * sizeof(double));
    double *py = malloc(nbodies * sizeof(double));
    double *pz = malloc(nbodies * sizeof(double));

    for (unsigned i = 0; i < nbodies; ++i) {
        px[i] = pos[i][0];
        py[i] = pos[i][1];
        pz[i] = pos[i][2];
    }

    #pragma omp parallel reduction(+:ene)
    {
        double *fx_priv = calloc(nbodies, sizeof(double));
        double *fy_priv = calloc(nbodies, sizeof(double));
        double *fz_priv = calloc(nbodies, sizeof(double));

        #pragma omp for schedule(dynamic, 16)
        for (unsigned i = 0; i < nbodies; ++i) {
            const double xi = px[i];
            const double yi = py[i];
            const double zi = pz[i];

            double fix = 0.0, fiy = 0.0, fiz = 0.0;

            for (unsigned j = i + 1; j < nbodies; ++j) {
                double rx = xi - px[j];
                double ry = yi - py[j];
                double rz = zi - pz[j];
                double d2 = rx * rx + ry * ry + rz * rz;

                if (d2 <= cut2) {
                    double inverse_d = 1.0 / sqrt(d2);
                    double inverse_d3 = inverse_d * inverse_d * inverse_d;

                    double fx = -rx * inverse_d3;
                    double fy = -ry * inverse_d3;
                    double fz = -rz * inverse_d3;

                    fix += fx;
                    fiy += fy;
                    fiz += fz;

                    fx_priv[j] -= fx;
                    fy_priv[j] -= fy;
                    fz_priv[j] -= fz;

                    ene -= inverse_d;
                }
            }

            fx_priv[i] += fix;
            fy_priv[i] += fiy;
            fz_priv[i] += fiz;
        }

        #pragma omp critical
        {
            for (unsigned i = 0; i < nbodies; ++i) {
                forces[i][0] += fx_priv[i];
                forces[i][1] += fy_priv[i];
                forces[i][2] += fz_priv[i];
            }
        }

        free(fx_priv);
        free(fy_priv);
        free(fz_priv);
    }

    free(px);
    free(py);
    free(pz);

    return ene;
}
