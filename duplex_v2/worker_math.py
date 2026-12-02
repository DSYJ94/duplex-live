"""Bounded, side-effect-free integer calculations for delegated workers."""
import ast
from math import gcd
import operator


CALCULATE = 'calculate_integer'
CONGRUENCES = 'solve_congruences'
INTEGER = {'type': 'integer', 'minimum': -10**9, 'maximum': 10**9}
DECLARATIONS = [
    dict(name=CALCULATE, description=(
        'Return the exact final integer for a requested arithmetic expression. '
        'Use only integers, parentheses, +, -, *, // and %. Division must be exact. '
        'Use only when the user needs the number itself as the final answer.'),
        parameters=dict(type='object', properties=dict(expression=dict(type='string')), required=['expression'])),
    dict(name=CONGRUENCES, description=(
        'Return the least positive integer satisfying simultaneous given remainder and divisor pairs. '
        'Copy all of the remainders and divisors in their original order. Use for the final result.'),
        parameters=dict(type='object', properties={
            key: dict(type='array', items=INTEGER, minItems=1, maxItems=16)
            for key in ('remainders', 'divisors')
        }, required=['remainders', 'divisors'])),
]
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def integer_expression(expression):
    if not isinstance(expression, str) or not 0 < len(expression) <= 200:
        raise ValueError('Expected a short integer expression')
    tree = ast.parse(expression.strip(), mode='eval')

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand)
            value = -operand if isinstance(node.op, ast.USub) else operand
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)) and (
                    not right or isinstance(node.op, ast.FloorDiv) and left % right):
                raise ValueError('Expected defined integer arithmetic')
            value = OPS[type(node.op)](left, right)
        else:
            raise ValueError('Unsupported arithmetic expression')
        if abs(value) > 10**18:
            raise ValueError('Integer exceeds the calculator range')
        return value

    return evaluate(tree.body)


def least_positive_solution(remainders, divisors):
    if (not isinstance(remainders, list) or not isinstance(divisors, list)
            or not 1 <= len(remainders) == len(divisors) <= 16
            or any(type(r) is not int or type(d) is not int or not 0 <= r < d <= 10**9
                   for r, d in zip(remainders, divisors, strict=True))):
        raise ValueError('Expected matching bounded remainder and positive divisor pairs')
    value, period = 0, 1
    for remainder, divisor in zip(remainders, divisors, strict=True):
        common = gcd(period, divisor)
        difference = remainder - value
        if difference % common:
            return None
        reduced = divisor // common
        multiplier = (difference // common * pow(period // common, -1, reduced)) % reduced
        value += period * multiplier
        period *= reduced
        if period > 10**18:
            raise ValueError('Combined divisor period exceeds the calculator range')
        value %= period
    answer = value or period
    if any(answer % d != r for r, d in zip(remainders, divisors, strict=True)):
        raise ArithmeticError('Calculation did not satisfy the supplied constraints')
    return answer


def tool_answer(name, args):
    if not isinstance(args, dict):
        raise ValueError('Expected structured calculation arguments')
    if name == CALCULATE and args.keys() == {'expression'}:
        value = integer_expression(args['expression'])
    elif name == CONGRUENCES and args.keys() == {'remainders', 'divisors'}:
        value = least_positive_solution(args['remainders'], args['divisors'])
    else:
        raise ValueError('Unexpected calculation request')
    return 'There is no integer satisfying those conditions.' if value is None else f'The answer is {value:,}.'
