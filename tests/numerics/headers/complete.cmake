# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
# Checks that mmj/numerics.hpp includes every public header: cmake -DINCLUDE_DIR=<repository>/include -P complete.cmake
# The headers in folders named detail are not public.
cmake_minimum_required(VERSION 3.21)
file(STRINGS ${INCLUDE_DIR}/mmj/numerics.hpp lines REGEX "^#include ")
file(GLOB_RECURSE headers RELATIVE ${INCLUDE_DIR}/mmj ${INCLUDE_DIR}/mmj/numerics/*.hpp)
list(FILTER headers EXCLUDE REGEX "/detail/")
set(missing "")
foreach(header IN LISTS headers)
    if(NOT "#include \"${header}\"" IN_LIST lines)
        string(APPEND missing "\n  ${header}")
    endif()
endforeach()
if(missing)
    message(FATAL_ERROR "mmj/numerics.hpp does not include:${missing}")
endif()
