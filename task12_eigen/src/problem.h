#pragma once

#include <vector>

#include "kernels.h"

// Стационарный перенос тепла: -(u_xx + u_yy) + c u_x = f в единичном квадрате, u = 0 на границе.
// Сетка m x m внутренних узлов, пятиточечная схема, уравнения умножены на h^2.
//   c = 0: матрица симметричная положительно определённая (чистая теплопроводность);
//   c > 0: матрица несимметричная (есть поток вдоль x). При c h < 2 она остаётся
//          с диагональным преобладанием, методы Крылова сходятся.
inline SparseRows heat_matrix(int m, double c) {
    const double flow = c / (2.0 * (m + 1));   // c h / 2
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(5 * static_cast<size_t>(m) * m);
    for (int i = 0; i < m; ++i) {   // i - номер по x, j - по y
        for (int j = 0; j < m; ++j) {
            const int row = i * m + j;
            entries.emplace_back(row, row, 4.0);
            if (i > 0) {
                entries.emplace_back(row, row - m, -1 - flow);
            }
            if (i < m - 1) {
                entries.emplace_back(row, row + m, -1 + flow);
            }
            if (j > 0) {
                entries.emplace_back(row, row - 1, -1.0);
            }
            if (j < m - 1) {
                entries.emplace_back(row, row + 1, -1.0);
            }
        }
    }
    SparseRows a(m * m, m * m);
    a.setFromTriplets(entries.begin(), entries.end());
    return a;
}

// Известное решение; правая часть строится как b = A x, поэтому ошибку можно измерить точно.
inline VectorXd known_solution(Index n) {
    VectorXd x(n);
    for (Index i = 0; i < n; ++i) {
        x[i] = 1 + std::sin(0.37 * i);
    }
    return x;
}
