#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Copyright (c) 2026 Matthew Jones
"""Translate the kernels in a PTX file to C++, so that a CPU can run the instructions nvcc generated.

PTX is what nvcc produces for the GPU before the last step, ptxas, turns it into machine code. Its arithmetic is
IEEE 754 with explicit fused multiply-adds, so a CPU gives the same results. This checks the accuracy
of GPU code without a GPU. It says nothing about speed.

    python3 tools/cuda/ptx_to_cpp.py kernels.ptx kernels.inc

It handles only what the kernels in tests/numerics/cuda/kernels.cu need, and stops with an error on
anything else: each kernel is named kernel_<name>, takes (const uint32_t* in, float* out, uint32_t n), is straight-line code with
branches, and reads and writes one element. The output is a table of functions, float(uint32_t).

What is not exact:
  - rcp.approx, rsqrt.approx, lg2.approx and ex2.approx give the correctly rounded result (rcp and rsqrt in double, with the low
    32 bits cleared), where a GPU has a small error.
  - ptxas may fuse a multiplication and addition that PTX leaves separate.
"""
import re
import sys

TYPES = {'f32': 'float', 'f64': 'double', 's16': 'std::int16_t', 'u16': 'std::uint16_t', 'b16': 'std::uint16_t',
         's32': 'std::int32_t', 'u32': 'std::uint32_t', 'b32': 'std::uint32_t',
         's64': 'std::int64_t', 'u64': 'std::uint64_t', 'b64': 'std::uint64_t'}
WIDE = {'s16': 's32', 'u16': 'u32', 's32': 's64', 'u32': 'u64'}
COMPARE = {'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=',
           'lo': '<', 'ls': '<=', 'hi': '>', 'hs': '>='}
BITWISE = {'and': '&', 'or': '|', 'xor': '^'}
ARITHMETIC = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/'}
SPECIAL = ('%tid.', '%ntid.', '%ctaid.', '%nctaid.')  # one thread, so thread and block 0


class Unsupported(Exception):
    pass


def register(name):
    return 'r_' + name[1:]


def operand(text, type_):
    """An operand, read as `type_`: a register, or a literal."""
    cpp = TYPES[type_]
    if text.startswith(SPECIAL):
        return f'{cpp}(0)'
    if text.startswith('%'):
        return f'get<{cpp}>({register(text)})'
    if text.startswith('0f'):
        return f'from_bits<float>(0x{text[2:]}u)'
    if text.startswith('0d'):
        return f'from_bits<double>(0x{text[2:]}ull)'
    if not re.fullmatch(r'-?(0x)?[0-9a-fA-F]+', text):
        raise Unsupported(text)
    return f'static_cast<{cpp}>({int(text, 0) % (1 << 64)}ull)'  # wraps to the same bits


def unsigned(type_):
    return 'u' + type_[1:]


def expression(op, args):
    """The value of an instruction, for all but setp and those that access memory. args[0] is the destination."""
    parts = op.split('.')
    name, mods, type_ = parts[0], parts[1:-1], parts[-1]
    if type_ not in TYPES:
        raise Unsupported(op)
    cpp, is_float = TYPES[type_], type_[0] == 'f'

    def arg(i, as_type=type_):
        return operand(args[i], as_type)

    if 'ftz' in mods and 'approx' not in mods:
        raise Unsupported(op)
    if name == 'mov':
        return arg(1)
    if is_float:
        if name in ARITHMETIC and mods in ([], ['rn']):
            return f'{arg(1)} {ARITHMETIC[name]} {arg(2)}'
        if name == 'fma' and mods == ['rn']:
            return f'std::fma({arg(1)}, {arg(2)}, {arg(3)})'
        if name == 'fma' and mods == ['rm'] and type_ == 'f32':
            return f'fma_down({arg(1)}, {arg(2)}, {arg(3)})'
        if name == 'sqrt' and mods == ['rn']:
            return f'std::sqrt({arg(1)})'
        if name == 'neg':
            return f'-{arg(1)}'
        if name == 'abs':
            return f'std::abs({arg(1)})'
        if name == 'copysign':  # the sign comes first
            return f'std::copysign({arg(2)}, {arg(1)})'
        if name in ('rcp', 'rsqrt', 'lg2', 'ex2') and 'approx' in mods:
            return f'{name}_approx({arg(1)})'
    if name == 'cvt':
        source = parts[-1]
        target = parts[-2]
        rounding = parts[1:-2]
        value = operand(args[1], source)
        if rounding == ['rzi']:
            value = f'std::trunc({value})'
        elif rounding == ['rni']:
            value = f'std::nearbyint({value})'
        elif rounding == ['sat'] and source == target == 'f32':
            return f'saturate({value})'
        elif rounding not in ([], ['rn']):
            raise Unsupported(op)
        return f'static_cast<{TYPES[target]}>({value})'
    if name == 'selp':
        return f'{register(args[3])} ? {arg(1)} : {arg(2)}'
    if not is_float:
        u = unsigned(type_)
        if name in ('add', 'sub') and not mods:
            return f'static_cast<{TYPES[u]}>({arg(1, u)} {ARITHMETIC[name]} {arg(2, u)})'
        if name == 'neg':
            return f'static_cast<{TYPES[u]}>(0 - {arg(1, u)})'
        if name == 'mul' and mods == ['lo']:
            return f'static_cast<{TYPES[u]}>({arg(1, u)} * {arg(2, u)})'
        if name == 'mad' and mods == ['lo']:
            return f'static_cast<{TYPES[u]}>({arg(1, u)} * {arg(2, u)} + {arg(3, u)})'
        if name in ('mul', 'mad') and mods == ['wide']:
            wide = WIDE[type_]
            # In unsigned arithmetic, so that the addition can wrap. The product of the signed values fits.
            product = f'static_cast<{TYPES[unsigned(wide)]}>({TYPES[wide]}({arg(1)}) * {TYPES[wide]}({arg(2)}))'
            return product if name == 'mul' else f'{product} + {operand(args[3], unsigned(wide))}'
        if name == 'not':
            return f'static_cast<{cpp}>(~{arg(1)})'
        if name in BITWISE:
            return f'static_cast<{cpp}>({arg(1)} {BITWISE[name]} {arg(2)})'
        if name in ('shl', 'shr'):
            return f'shift_{"left" if name == "shl" else "right"}({arg(1)}, {operand(args[2], "u32")})'
        if name in ('min', 'max') and not mods:
            return f'std::{name}({arg(1)}, {arg(2)})'
    raise Unsupported(op)


def compare(op, args):
    """setp: p = a <op> b."""
    _, test, type_ = op.split('.')
    a, b = operand(args[1], type_), operand(args[2], type_)
    if type_[0] == 'f' and test == 'nan':
        return f'(std::isnan({a}) || std::isnan({b}))'
    if type_[0] == 'f' and len(test) == 3 and test[2] == 'u':  # true also if either is a NaN
        return f'({a} {COMPARE[test[:2]]} {b} || std::isnan({a}) || std::isnan({b}))'
    return f'({a} {COMPARE[test]} {b})'


def statement(text):
    """One PTX instruction as C++, without its predicate."""
    op, _, rest = text.partition(' ')
    parts = op.split('.')

    # An f64 as its two halves, low first: mov.b64 {%lo, %hi}, %fd; and the reverse. %temp is a half that is unused.
    m = re.fullmatch(r'mov\.b64 \{(\S+), (\S+)\}, (%\S+)', text)
    if m:
        halves = [(m[1], 0), (m[2], 32)]
        return ' '.join(f'put({register(r)}, static_cast<std::uint32_t>({register(m[3])} >> {shift}));'
                        for r, shift in halves if r != '%temp')
    m = re.fullmatch(r'mov\.b64 (%\S+), \{(\S+), (\S+)\}', text)
    if m:
        return (f'put({register(m[1])}, std::uint64_t({operand(m[2], "u32")}) | '
                f'std::uint64_t({operand(m[3], "u32")}) << 32);')

    args = [a.strip() for a in rest.split(',')]
    if parts[0] == 'bra':
        return f'goto {args[0].replace("$", "")};'
    if parts[0] == 'ret':
        return 'return result;'
    if op.startswith('ld.param.'):  # n is 1; the pointers are not used, because only one element is
        return f'put({register(args[0])}, std::uint{parts[2][1:]}_t{{1}});'
    if op.startswith('cvta.to.global.'):
        return f'put({register(args[0])}, std::uint64_t{{1}});'
    if op == 'ld.global.u32' or op == 'ld.global.b32':
        return f'put({register(args[0])}, input);'
    if op == 'st.global.f32' or op == 'st.global.b32' or op == 'st.global.u32':
        return f'result = {operand(args[1], "f32")};'
    if parts[0] == 'setp':
        if '|' in args[0] or len(args) != 3:
            raise Unsupported(text)
        return f'{register(args[0])} = {compare(op, args)};'
    if parts[-1] == 'pred':
        if parts[0] == 'not':
            return f'{register(args[0])} = !{register(args[1])};'
        return f'{register(args[0])} = {register(args[1])} {BITWISE[parts[0]]} {register(args[2])};'
    return f'put({register(args[0])}, {expression(op, args)});'


def kernel(name, body):
    body = re.sub(r'//.*', '', body)
    # Blocks that only name a scratch register.
    body = re.sub(r'\{\s*\.reg \.b32 %temp;\s*(mov\.b64[^;]*;)\s*\}', r'\1', body)
    registers = sorted(set(re.findall(r'%(?:p|rs|rd|r|fd|f)\d+\b', body)))
    out = [f'float {name}(std::uint32_t input)', '{', '    [[maybe_unused]] float result = 0;']
    out += [f'    [[maybe_unused]] {"bool" if r.startswith("%p") else "std::uint64_t"} {register(r)}{{}};'
            for r in registers]
    for text in re.split(r';|(?<=:)\s*\n', body):
        text = ' '.join(text.split())
        if not text or text.startswith('.reg '):
            continue
        if re.fullmatch(r'\$\w+:', text):
            out.append(f'{text.replace("$", "")};')
            continue
        m = re.fullmatch(r'@(!?)(%p\d+) (.*)', text)
        try:
            if m:
                out.append(f'    if ({m[1]}{register(m[2])}) {{ {statement(m[3])} }}')
            else:
                out.append(f'    {statement(text)}')
        except (Unsupported, KeyError, IndexError) as e:
            raise SystemExit(f'{name}: cannot translate "{text}" ({e!r})')
    return out + ['    return result;', '}', '']


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: ptx_to_cpp.py <in.ptx> <out.inc>')
    with open(sys.argv[1]) as f:
        ptx = f.read()
    kernels = re.findall(r'\.entry (\w+)\(.*?\)\n(?:\.\w+[^\n]*\n)*\{\n(.*?)\n\}\n', ptx, re.S)
    if len(kernels) != ptx.count('.entry '):
        raise SystemExit(f'found {len(kernels)} of {ptx.count(".entry ")} kernels')
    out = ['// Written by tools/cuda/ptx_to_cpp.py.', '']
    for name, body in kernels:
        out += kernel(name, body)
    out.append('constexpr PtxKernel ptx_kernels[] = {')
    out += [f'    {{"{name.removeprefix("kernel_")}", {name}}},' for name, _ in kernels]
    out.append('};')
    with open(sys.argv[2], 'w') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
