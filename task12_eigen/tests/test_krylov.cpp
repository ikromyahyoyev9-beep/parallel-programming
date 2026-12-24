// Проверка собственных решателей. Запуск: test_krylov <число потоков>
#include <cstdio>
#include <cstdlib>

#include "krylov.h"
#include "problem.h"

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("FAILED: %s\n", what);
        ++failures;
    }
}

template <class Matrix>
void check_solvers(const Matrix& a, bool symmetric) {
    const VectorXd exact = known_solution(a.rows());
    const VectorXd b = a * exact;
    const auto accurate = [&](const SolveResult& result) {
        return result.converged && (b - a * result.x).norm() < 2e-10 * b.norm() && (result.x - exact).norm() < 1e-6;
    };
    check(accurate(gmres(a, b, 1e-10, 5000)), "GMRES");
    check(accurate(gmres(a, b, 1e-10, 5000, 7)), "GMRES(7)");
    check(accurate(gmres(a, b, 1e-10, 5000, 30, Orthogonalization::Modified)), "GMRES, modified Gram-Schmidt");
    check(accurate(bicgstab(a, b, 1e-10, 5000)), "BiCGStab");
    if (symmetric) {
        check(accurate(conjugate_gradient(a, b, 1e-10, 5000)), "CG");
    }
}

}   // namespace

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 1;
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    for (const double c : {0.0, 30.0}) {
        const SparseRows sparse = heat_matrix(20, c);
        const DenseRows dense = sparse;
        check((dense - dense.transpose()).norm() == 0 || c != 0, "matrix is symmetric only for c = 0");
        check_solvers(sparse, c == 0);
        check_solvers(dense, c == 0);

        const VectorXd x = known_solution(sparse.rows());
        VectorXd y_sparse(x.size()), y_dense(x.size());
        multiply(sparse, x, y_sparse);
        multiply(dense, x, y_dense);
        check((y_sparse - dense * x).norm() < 1e-12 && (y_dense - y_sparse).norm() < 1e-12, "matrix-vector product");
    }

    // Меньше строк, чем потоков
    check_solvers(heat_matrix(2, 1.0), false);

    // GMRES без рестарта находит решение не более чем за n шагов
    const SparseRows small = heat_matrix(4, 5);
    check(gmres(small, small * known_solution(16), 1e-12, 100, 16).iterations <= 16, "GMRES finite termination");

    // Нулевая правая часть, исчерпанный лимит итераций, ноль на диагонали
    check(bicgstab(small, VectorXd::Zero(16), 1e-10, 10).x.norm() == 0, "zero right-hand side");
    check(!conjugate_gradient(heat_matrix(20, 0), VectorXd::Ones(400).eval(), 1e-10, 3).converged, "iteration limit");
    bool thrown = false;
    try {
        DenseRows zero_diagonal(2, 2);
        zero_diagonal << 0, 1, 1, 0;
        gmres(zero_diagonal, VectorXd::Ones(2), 1e-10, 10);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    check(thrown, "zero diagonal is reported");

    if (failures == 0) {
        std::printf("all tests passed, threads = %d\n", threads);
    }
    return failures != 0;
}
