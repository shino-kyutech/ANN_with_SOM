#pragma once
#include "som_v3.h"
// ごく粗い学習用
SOMStage schedule[] = {
    {.epochs = 10, .num_inputs = 9 , .eta0 = 0.6, .sigma0 = 3.0},   // 9×9：初期種作り
    {.epochs = 10, .num_inputs = 17, .eta0 = 0.5, .sigma0 = 4.0},   // 17×17
    {.epochs = 10, .num_inputs = 33, .eta0 = 0.3, .sigma0 = 5.0},   // 33×33
    {.epochs = 10, .num_inputs = 65, .eta0 = 0.2, .sigma0 = 6.0},   // 65×65
    {.epochs = 10, .num_inputs = 129, .eta0 = 0.15, .sigma0 = 3.5}, // 129×129 {1600, 0.15, 7.5} のsigma0を半分
    {.epochs = 10, .num_inputs = 257, .eta0 = 0.08, .sigma0 = 3.0},  // 257×257 {3200, 0.08, 9.0}（仕上げ） のsigma0を3分の1
    {.epochs = 64, .num_inputs = 513, .eta0 = 0.05, .sigma0 = 2.5},  // 513×513
    {.epochs = 120, .num_inputs = 1025, .eta0 = 0.03, .sigma0 = 2.0},  // 1025×1025
    {.epochs = 250, .num_inputs = 2049, .eta0 = 0.02, .sigma0 = 1.5}   // 2049×2049
};
