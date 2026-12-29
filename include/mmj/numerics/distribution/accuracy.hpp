// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (c) 2026 Matthew Jones
// distribution/accuracy.hpp
/// @file
/// @brief Selects a version of a distribution class (standard, improved, accurate or reference) by
///        template argument.
///
/// The distribution classes name their versions as static functions, such as
/// `NormalPolarScaleClassical::accurate`. That is the simplest way to call one. This header is for code
/// that runs over several versions, such as tests and benchmarks. It works with any class that has
/// the same static functions, and the distribution headers do not depend on it.
#pragma once

#include <type_traits>

#include "../detail/host_device.hpp"

namespace mmj::numerics::distribution {

/// @brief The versions a distribution class can have.
enum class Accuracy
{
    /// The textbook formula, `D::standard`. A baseline.
    Standard,
    /// A better formula that is not the best one, `D::improved`. Only some classes have it.
    Improved,
    /// The recommended version, `D::accurate`.
    Accurate,
    /// The formula in `double`, rounded once, `D::reference`. The others are measured against it.
    Reference,
};

/// @brief The name of the static function that `a` selects, such as "accurate".
///
/// @param a The version.
/// @return The name, in lower case.
constexpr const char* to_string(Accuracy a) noexcept
{
    switch (a)
    {
    case Accuracy::Standard: return "standard";
    case Accuracy::Improved: return "improved";
    case Accuracy::Accurate: return "accurate";
    case Accuracy::Reference: return "reference";
    }
    return "";
}

/// @brief Whether the distribution class `D` has the version `A`.
///
/// For example, `HasAccuracy<CosineHemisphere, Accuracy::Improved>` is true and
/// `HasAccuracy<Exponential, Accuracy::Improved>` is false.
///
/// @tparam D A distribution class.
/// @tparam A The version.
template <class D, Accuracy A>
concept HasAccuracy = (A == Accuracy::Standard && requires { &D::standard; }) ||
                      (A == Accuracy::Improved && requires { &D::improved; }) ||
                      (A == Accuracy::Accurate && requires { &D::accurate; }) ||
                      (A == Accuracy::Reference && requires { &D::reference; });

namespace detail {

template <class F>
struct InputOf;

template <class T>
struct InputOf<float (*)(T)>
{
    using type = T;
};

} // namespace detail

/// @brief The input type of the distribution class `D`: `uint32_t`, or `float` for the `*F` classes.
///
/// @tparam D A distribution class.
template <class D>
using InputType = typename detail::InputOf<decltype(&D::reference)>::type;

/// @brief Evaluates the version `A` of the distribution class `D`.
///
/// `evaluate<NormalPolarScaleClassical, Accuracy::Accurate>(x)` is `NormalPolarScaleClassical::accurate(x)`.
/// Asking for a version that the class does not have is a compile error; see HasAccuracy.
///
/// @tparam D A distribution class.
/// @tparam A The version.
/// @param x The input, as the class's own functions take it.
/// @return The result of the static function that `A` names.
template <class D, Accuracy A>
    requires HasAccuracy<D, A>
MMJ_NUMERICS_HD float evaluate(InputType<D> x)
{
    if constexpr (A == Accuracy::Standard)
        return D::standard(x);
    else if constexpr (A == Accuracy::Improved)
        return D::improved(x);
    else if constexpr (A == Accuracy::Accurate)
        return D::accurate(x);
    else
        return D::reference(x);
}

/// @brief An Accuracy as a type, so that a function argument can carry it at compile time.
///
/// @tparam A The version.
template <Accuracy A>
using AccuracyConstant = std::integral_constant<Accuracy, A>;

/// @brief Calls `f` once for each version that the distribution class `D` has, in enum order.
///
/// ```cpp
/// for_each_accuracy<UniformSphere>([&]<Accuracy A>(AccuracyConstant<A>) {
///     run(to_string(A), evaluate<UniformSphere, A>);
/// });
/// ```
///
/// @tparam D A distribution class.
/// @tparam F A callable that takes any AccuracyConstant.
/// @param f The callable.
template <class D, class F>
constexpr void for_each_accuracy(F&& f)
{
    auto call = [&]<Accuracy A>(AccuracyConstant<A> a) {
        if constexpr (HasAccuracy<D, A>)
            f(a);
    };
    call(AccuracyConstant<Accuracy::Standard>{});
    call(AccuracyConstant<Accuracy::Improved>{});
    call(AccuracyConstant<Accuracy::Accurate>{});
    call(AccuracyConstant<Accuracy::Reference>{});
}

} // namespace mmj::numerics::distribution
