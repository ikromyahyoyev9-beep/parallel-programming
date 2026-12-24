#pragma once

#include <omp.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>

// Параллельные ядра, из которых собраны все методы Крылова.
// Каждый поток получает свой непрерывный диапазон строк [begin, begin + size);
// внутри диапазона работает один поток, а векторизацию (SIMD) делает Eigen.

using Eigen::Index;
using Eigen::VectorXd;
using DenseRows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using SparseRows = Eigen::SparseMatrix<double, Eigen::RowMajor>;   // формат CSR

template <class Work>
void for_each_thread(Index n, Work&& work) {
#pragma omp parallel
    {
        const Index thread = omp_get_thread_num(), threads = omp_get_num_threads();
        const Index begin = n * thread / threads;
        work(begin, n * (thread + 1) / threads - begin);
    }
}

// Скалярное произведение: единственное место, где потоки обязаны обменяться данными.
inline double dot(const Eigen::Ref<const VectorXd>& x, const Eigen::Ref<const VectorXd>& y) {
    const Index n = x.size();
    double sum = 0;
#pragma omp parallel reduction(+ : sum)
    {
        const Index thread = omp_get_thread_num(), threads = omp_get_num_threads();
        const Index begin = n * thread / threads, size = n * (thread + 1) / threads - begin;
        sum += x.segment(begin, size).dot(y.segment(begin, size));
    }
    return sum;
}

inline double norm(const VectorXd& x) {
    return std::sqrt(dot(x, x));
}

// y += a x
inline void axpy(double a, const Eigen::Ref<const VectorXd>& x, VectorXd& y) {
    for_each_thread(x.size(), [&](Index begin, Index size) { y.segment(begin, size) += a * x.segment(begin, size); });
}

// z = d * x поэлементно: применение диагонального предобуславливателя (Якоби)
inline void scale(const VectorXd& d, const VectorXd& x, VectorXd& z) {
    for_each_thread(x.size(), [&](Index begin, Index size) {
        z.segment(begin, size) = d.segment(begin, size).cwiseProduct(x.segment(begin, size));
    });
}

// y = A x, плотная матрица
inline void multiply(const DenseRows& a, const VectorXd& x, VectorXd& y) {
    for_each_thread(a.rows(),
                    [&](Index begin, Index size) { y.segment(begin, size).noalias() = a.middleRows(begin, size) * x; });
}

// y = A x, разреженная матрица (SpMV). Матрица должна быть сжата (makeCompressed).
inline void multiply(const SparseRows& a, const VectorXd& x, VectorXd& y) {
    const int* start = a.outerIndexPtr();
    const int* col = a.innerIndexPtr();
    const double* value = a.valuePtr();
    for_each_thread(a.rows(), [&](Index begin, Index size) {
        for (Index i = begin; i < begin + size; ++i) {
            double sum = 0;
            for (int k = start[i]; k < start[i + 1]; ++k) {
                sum += value[k] * x[col[k]];
            }
            y[i] = sum;
        }
    });
}
