/* -*- c++ -*- */
/*
 * Copyright 2026 Free Software Foundation, Inc.
 *
 * This file is part of VOLK
 *
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "volk_test.h"
#include <gtest/gtest.h>
#include <volk/volk.h>
#include <volk/volk_alloc.hh>
#include <random>

// Lengths on both sides of every block and remainder boundary of the SIMD loops
static constexpr std::array<size_t, 18> dot_prod_sizes{ 0,  1,  7,   8,   9,   15,
                                                        16, 17, 31,  32,  33,  63,
                                                        64, 65, 127, 128, 129, 1023 };

class volk_32f_x2_dot_prod_32f_test : public VolkTest
{
};

TEST_P(volk_32f_x2_dot_prod_32f_test, exact_for_small_integers)
{
    initialize_test(GetParam());
    // An unaligned implementation gets buffers that start one element late
    const size_t offset = is_aligned_implementation ? 0 : 1;

    // Small integers: every product and partial sum is exact in binary32, so
    // each implementation must return the exact result, whatever its summation order
    std::minstd_rand rng(1);
    std::uniform_int_distribution<int> dist(-8, 8);
    volk::vector<float> input(vector_length + offset);
    volk::vector<float> taps(vector_length + offset);
    int64_t sum = 0;
    for (size_t i = offset; i < input.size(); ++i) {
        const int a = dist(rng), b = dist(rng);
        input[i] = float(a);
        taps[i] = float(b);
        sum += a * b;
    }

    volk::vector<float> result(1);
    volk_32f_x2_dot_prod_32f_manual(result.data(),
                                    input.data() + offset,
                                    taps.data() + offset,
                                    vector_length,
                                    implementation_name.c_str());
    EXPECT_EQ(result[0], float(sum));
}

INSTANTIATE_TEST_SUITE_P(
    volk_32f_x2_dot_prod_32f,
    volk_32f_x2_dot_prod_32f_test,
    testing::Combine(testing::ValuesIn(get_kernel_implementation_name_list(
                         volk_32f_x2_dot_prod_32f_get_func_desc())),
                     testing::ValuesIn(dot_prod_sizes)),
    generate_volk_test_name());
