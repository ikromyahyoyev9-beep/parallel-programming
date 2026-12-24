#pragma once

#include <cmath>
#include <stdexcept>

#include "kernels.h"

// Собственные решатели A x = b. Matrix - DenseRows или SparseRows: алгоритм один и тот же,
// меняется только функция multiply. Предобуславливатель - диагональный,
// остановка по условию |b - A x| <= tolerance * |b|, начальное приближение x = 0.

struct SolveResult {
    VectorXd x;
    int iterations = 0;
    bool converged = false;
};

template <class Matrix>
VectorXd inverse_diagonal(const Matrix& a) {
    const VectorXd diagonal = a.diagonal();
    if ((diagonal.array() == 0).any()) {
        throw std::invalid_argument("zero on the diagonal: Jacobi preconditioner is not applicable");
    }
    return diagonal.cwiseInverse();
}

// Метод сопряжённых градиентов. Только для симметричных положительно определённых матриц.
// На итерацию: 1 умножение на A, 3 скалярных произведения.
template <class Matrix>
SolveResult conjugate_gradient(const Matrix& a, const VectorXd& b, double tolerance, int max_iterations) {
    const Index n = b.size();
    const VectorXd inv_diag = inverse_diagonal(a);
    const double target = tolerance * norm(b);
    SolveResult result{VectorXd::Zero(n)};
    VectorXd r = b, z(n), ap(n);
    scale(inv_diag, r, z);
    VectorXd p = z;
    double rz = dot(r, z);
    double residual = norm(r);
    while (residual > target && result.iterations < max_iterations) {
        multiply(a, p, ap);
        const double alpha = rz / dot(p, ap);
        axpy(alpha, p, result.x);
        axpy(-alpha, ap, r);
        scale(inv_diag, r, z);
        const double rz_new = dot(r, z);
        const double beta = rz_new / rz;
        rz = rz_new;
        for_each_thread(n, [&](Index begin, Index size) {   // p = z + beta p
            p.segment(begin, size) = z.segment(begin, size) + beta * p.segment(begin, size);
        });
        residual = norm(r);
        ++result.iterations;
    }
    result.converged = residual <= target;
    return result;
}

// Стабилизированный метод бисопряжённых градиентов. Любая невырожденная матрица, A^T не нужна.
// На итерацию: 2 умножения на A, 5 скалярных произведений.
template <class Matrix>
SolveResult bicgstab(const Matrix& a, const VectorXd& b, double tolerance, int max_iterations) {
    const Index n = b.size();
    const VectorXd inv_diag = inverse_diagonal(a);
    const double target = tolerance * norm(b);
    SolveResult result{VectorXd::Zero(n)};
    VectorXd r = b, shadow = b;
    VectorXd p = VectorXd::Zero(n), v = p, y(n), z(n), t(n);
    double rho = 1, alpha = 1, omega = 1;
    double residual = norm(r);
    while (residual > target && result.iterations < max_iterations) {
        const double rho_new = dot(shadow, r);
        const double beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        for_each_thread(n, [&](Index begin, Index size) {   // p = r + beta (p - omega v)
            p.segment(begin, size) =
                r.segment(begin, size) + beta * (p.segment(begin, size) - omega * v.segment(begin, size));
        });
        scale(inv_diag, p, y);
        multiply(a, y, v);
        alpha = rho / dot(shadow, v);
        axpy(-alpha, v, r);
        scale(inv_diag, r, z);
        multiply(a, z, t);
        const double tt = dot(t, t);
        omega = tt > 0 ? dot(t, r) / tt : 0;
        for_each_thread(n, [&](Index begin, Index size) {
            result.x.segment(begin, size) += alpha * y.segment(begin, size) + omega * z.segment(begin, size);
            r.segment(begin, size) -= omega * t.segment(begin, size);
        });
        residual = norm(r);
        ++result.iterations;
        if (rho == 0 || omega == 0 || !std::isfinite(residual)) {
            break;   // вырождение метода: дальше делить не на что
        }
    }
    result.converged = residual <= target;
    return result;
}

// Способ ортогонализации нового вектора к k + 1 векторам базиса:
//   Modified - модифицированный Грам-Шмидт: векторы по одному, k + 1 синхронизаций потоков;
//   Repeated - классический, выполненный дважды: все векторы сразу, 2 синхронизации.
enum class Orthogonalization { Modified, Repeated };

// GMRES(restart). Любая невырожденная матрица, но хранит restart + 1 векторов базиса.
template <class Matrix>
SolveResult gmres(const Matrix& a, const VectorXd& b, double tolerance, int max_iterations, int restart = 30,
                  Orthogonalization method = Orthogonalization::Repeated) {
    const Index n = b.size();
    const VectorXd inv_diag = inverse_diagonal(a);
    const double target = tolerance * norm(b);
    SolveResult result{VectorXd::Zero(n)};
    Eigen::MatrixXd basis(n, restart + 1);
    Eigen::MatrixXd h = Eigen::MatrixXd::Zero(restart + 1, restart);
    VectorXd cs(restart), sn(restart), g(restart + 1);
    VectorXd r = b, w(n), z(n);
    double residual = norm(r);

    while (residual > target && result.iterations < max_iterations) {
        for_each_thread(
            n, [&](Index begin, Index size) { basis.col(0).segment(begin, size) = r.segment(begin, size) / residual; });
        g.setZero();
        g(0) = residual;
        int k = 0;
        while (k < restart && residual > target && result.iterations < max_iterations) {
            // w = A D^{-1} v_k. Предобуславливание справа: невязка остаётся истинной.
            for_each_thread(n, [&](Index begin, Index size) {
                z.segment(begin, size) = inv_diag.segment(begin, size).cwiseProduct(basis.col(k).segment(begin, size));
            });
            multiply(a, z, w);

            h.col(k).setZero();
            if (method == Orthogonalization::Modified) {
                for (int i = 0; i <= k; ++i) {   // потоки ждут друг друга на каждом векторе
                    h(i, k) = dot(basis.col(i), w);
                    axpy(-h(i, k), basis.col(i), w);
                }
            } else {
                for (int pass = 0; pass < 2; ++pass) {
                    VectorXd coefficients = VectorXd::Zero(k + 1);   // V^T w
                    for_each_thread(n, [&](Index begin, Index size) {
                        const VectorXd part = basis.block(begin, 0, size, k + 1).transpose() * w.segment(begin, size);
#pragma omp critical
                        coefficients += part;
                    });
                    for_each_thread(n, [&](Index begin, Index size) {   // w -= V (V^T w)
                        w.segment(begin, size).noalias() -= basis.block(begin, 0, size, k + 1) * coefficients;
                    });
                    h.col(k).head(k + 1) += coefficients;
                }
            }
            const double length = norm(w);

            // Вращения Гивенса превращают хессенбергову матрицу в треугольную.
            for (int i = 0; i < k; ++i) {
                const double upper = cs(i) * h(i, k) + sn(i) * h(i + 1, k);
                h(i + 1, k) = -sn(i) * h(i, k) + cs(i) * h(i + 1, k);
                h(i, k) = upper;
            }
            const double diagonal = std::hypot(h(k, k), length);
            if (diagonal == 0) {
                throw std::runtime_error("GMRES breakdown: matrix is singular");
            }
            cs(k) = h(k, k) / diagonal;
            sn(k) = length / diagonal;
            h(k, k) = diagonal;
            g(k + 1) = -sn(k) * g(k);
            g(k) *= cs(k);
            residual = std::abs(g(k + 1));   // невязка известна без вычисления x
            ++k;
            ++result.iterations;
            if (residual > target) {
                for_each_thread(n, [&](Index begin, Index size) {
                    basis.col(k).segment(begin, size) = w.segment(begin, size) / length;
                });
            }
        }
        // x += D^{-1} V y, где H y = g
        const VectorXd y = h.topLeftCorner(k, k).triangularView<Eigen::Upper>().solve(g.head(k));
        for_each_thread(n, [&](Index begin, Index size) {
            z.segment(begin, size).noalias() = basis.block(begin, 0, size, k) * y;
            result.x.segment(begin, size) += inv_diag.segment(begin, size).cwiseProduct(z.segment(begin, size));
        });
        multiply(a, result.x, w);
        for_each_thread(n, [&](Index begin, Index size) {
            r.segment(begin, size) = b.segment(begin, size) - w.segment(begin, size);
        });
        residual = norm(r);
    }
    result.converged = residual <= target;
    return result;
}
