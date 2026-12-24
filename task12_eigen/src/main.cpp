// Задача 12. Eigen: решить СЛАУ, написать и сравнить решатели для плотных, разреженных
// и симметричных матриц; что быстрее и насколько.
//
// Запуск: compare_solvers [m_dense = 45] [m_sparse = 200] [потоков = все]     (неизвестных m^2)
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cstdio>
#include <string>
#include <unsupported/Eigen/IterativeSolvers>

#include "krylov.h"
#include "problem.h"

namespace {

using Eigen::MatrixXd;
using SparseColumns = Eigen::SparseMatrix<double>;   // формат CSC, нужен прямым разреженным методам

constexpr double tolerance = 1e-10;
constexpr int max_iterations = 20000;
int threads = 1;
std::FILE* csv = nullptr;

void set_threads(int count) {
    omp_set_num_threads(count);
    Eigen::setNbThreads(count);
}

template <class Function>
double best_time(int repeats, Function&& run) {
    double best = 1e300;
    for (int i = 0; i < repeats; ++i) {
        const double start = omp_get_wtime();
        run();
        best = std::min(best, omp_get_wtime() - start);
    }
    return best;
}

// Прямые методы: разложение + подстановка.
template <class Solver, class Matrix>
SolveResult direct(const Matrix& a, const VectorXd& b) {
    const Solver solver(a);
    return {solver.solve(b), 0, true};
}

// Итерационные методы Eigen с теми же допуском и предобуславливателем, что и собственные.
template <class Solver, class Matrix>
SolveResult eigen_iterative(const Matrix& a, const VectorXd& b) {
    Solver solver;
    solver.setTolerance(tolerance);
    solver.setMaxIterations(max_iterations);
    solver.compute(a);
    const VectorXd x = solver.solve(b);
    return {x, static_cast<int>(solver.iterations()), solver.info() == Eigen::Success};
}

template <class Matrix>
class Comparison {
   public:
    Comparison(const std::string& title, const Matrix& a) : title_(title), a_(a), exact_(known_solution(a.rows())) {
        b_ = a * exact_;
        std::printf("\n%s, n = %d\n", title.c_str(), static_cast<int>(a.rows()));
        std::printf("  %-26s %11s %11s %8s %6s %9s %9s\n", "method", "1 thread,ms", "parallel,ms", "speedup", "iter",
                    "residual", "error");
    }

    const VectorXd& b() const {
        return b_;
    }

    template <class Solve>
    void add(const char* method, Solve&& solve) {
        SolveResult result;
        // Замеры с 1 и с threads потоками чередуются: так посторонняя нагрузка искажает их одинаково.
        double serial = 1e300, parallel = 1e300;
        const double begin = omp_get_wtime();
        for (int round = 0; round < 7 && (round < 3 || omp_get_wtime() - begin < 5); ++round) {
            set_threads(1);
            serial = std::min(serial, best_time(1, [&] { result = solve(); }));
            set_threads(threads);
            parallel = std::min(parallel, best_time(1, [&] { result = solve(); }));
        }
        const double residual = (b_ - a_ * result.x).norm() / b_.norm();
        const double error = (result.x - exact_).cwiseAbs().maxCoeff();
        const std::string iterations = result.iterations ? std::to_string(result.iterations) : "-";
        std::printf("  %-26s %11.2f %11.2f %8.2f %6s %9.1e %9.1e%s\n", method, serial * 1e3, parallel * 1e3,
                    serial / parallel, iterations.c_str(), residual, error, result.converged ? "" : "  NOT CONVERGED");
        if (csv) {
            std::fprintf(csv, "%s,%d,%s,%.4f,%.4f,%d,%.2e,%.2e\n", title_.c_str(), static_cast<int>(a_.rows()), method,
                         serial * 1e3, parallel * 1e3, result.iterations, residual, error);
        }
    }

    // Методы, которым всё равно, как хранится матрица.
    void add_krylov(bool symmetric) {
        add("own GMRES(30)", [&] { return gmres(a_, b_, tolerance, max_iterations); });
        add("Eigen GMRES(30)", [&] { return eigen_iterative<Eigen::GMRES<Matrix>>(a_, b_); });
        add("own BiCGStab", [&] { return bicgstab(a_, b_, tolerance, max_iterations); });
        add("Eigen BiCGSTAB", [&] { return eigen_iterative<Eigen::BiCGSTAB<Matrix>>(a_, b_); });
        if (symmetric) {
            add("own CG", [&] { return conjugate_gradient(a_, b_, tolerance, max_iterations); });
            add("Eigen CG",
                [&] { return eigen_iterative<Eigen::ConjugateGradient<Matrix, Eigen::Lower | Eigen::Upper>>(a_, b_); });
        }
    }

   private:
    std::string title_;
    const Matrix& a_;
    VectorXd exact_, b_;
};

void compare_dense(int m, double c) {
    const bool symmetric = c == 0;
    const DenseRows a = heat_matrix(m, c);
    const MatrixXd by_columns = a;
    Comparison<DenseRows> table(symmetric ? "dense symmetric" : "dense nonsymmetric", a);
    table.add("LU (PartialPivLU)", [&] { return direct<Eigen::PartialPivLU<MatrixXd>>(by_columns, table.b()); });
    if (symmetric) {
        table.add("Cholesky (LLT)", [&] { return direct<Eigen::LLT<MatrixXd>>(by_columns, table.b()); });
    }
    table.add_krylov(symmetric);
}

void compare_sparse(int m, double c) {
    const bool symmetric = c == 0;
    const SparseRows a = heat_matrix(m, c);
    const SparseColumns by_columns = a;
    Comparison<SparseRows> table(symmetric ? "sparse symmetric" : "sparse nonsymmetric", a);
    table.add("LU (SparseLU)", [&] { return direct<Eigen::SparseLU<SparseColumns>>(by_columns, table.b()); });
    if (symmetric) {
        table.add("Cholesky (SimplicialLLT)",
                  [&] { return direct<Eigen::SimplicialLLT<SparseColumns>>(by_columns, table.b()); });
    }
    table.add_krylov(symmetric);
}

// Два способа ортогонализации в GMRES: арифметики в Repeated вдвое больше, но потоки реже ждут друг друга.
void compare_orthogonalization(int m) {
    const SparseRows a = heat_matrix(m, 40);
    Comparison<SparseRows> table("orthogonalization in GMRES", a);
    table.add("Modified Gram-Schmidt",
              [&] { return gmres(a, table.b(), tolerance, max_iterations, 30, Orthogonalization::Modified); });
    table.add("Repeated Gram-Schmidt",
              [&] { return gmres(a, table.b(), tolerance, max_iterations, 30, Orthogonalization::Repeated); });
}

// Почему ускорение именно такое: отдельно каждое ядро методов Крылова.
void profile_kernels(int m) {
    const SparseRows a = heat_matrix(m, 0);
    const VectorXd x = known_solution(a.rows());
    VectorXd y = x;
    volatile double sink = 0;   // чтобы компилятор не выбросил dot
    std::printf("\nKernels, n = %d, time in us\n  threads      SpMV       dot      axpy\n", static_cast<int>(a.rows()));
    for (int count = 1;; count = std::min(2 * count, threads)) {
        set_threads(count);
        const double spmv = best_time(300, [&] { multiply(a, x, y); });
        const double product = best_time(300, [&] { sink = sink + dot(x, y); });
        const double update = best_time(300, [&] { axpy(1e-9, x, y); });
        std::printf("  %7d  %8.1f  %8.1f  %8.1f\n", count, spmv * 1e6, product * 1e6, update * 1e6);
        if (count == threads) {
            break;
        }
    }
}

}   // namespace

int main(int argc, char** argv) {
    const int m_dense = argc > 1 ? std::stoi(argv[1]) : 45;
    const int m_sparse = argc > 2 ? std::stoi(argv[2]) : 200;
    threads = argc > 3 ? std::stoi(argv[3]) : omp_get_max_threads();
    if (m_dense < 2 || m_sparse < 2 || threads < 1) {
        std::fprintf(stderr, "usage: compare_solvers [m_dense >= 2] [m_sparse >= 2] [threads >= 1]\n");
        return 1;
    }
    csv = std::fopen("results.csv", "w");
    if (csv) {
        std::fprintf(csv, "case,n,method,serial_ms,parallel_ms,iterations,residual,error\n");
    }
    std::printf("threads = %d, tolerance = %g, SIMD: %s\n", threads, tolerance, Eigen::SimdInstructionSetsInUse());

    for (const double c : {40.0, 0.0}) {
        compare_dense(m_dense, c);
        compare_sparse(m_dense, c);   // та же система, но нули не хранятся
        compare_sparse(m_sparse, c);
    }
    compare_orthogonalization(m_dense);
    compare_orthogonalization(m_sparse);
    profile_kernels(m_sparse);
    profile_kernels(1000);   // векторы уже не помещаются в кэш
    if (csv) {
        std::fclose(csv);
    }
}
