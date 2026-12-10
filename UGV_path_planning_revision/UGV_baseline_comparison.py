"""Reproduce the A* and Basic Theta* baselines with Python 3.10+.

Usage: python UGV_baseline_comparison.py UGV_HQQL_AdaptiveAPF_Final_Figure.m
The MATLAB file is read as text. No Q-learning training is performed.
"""

import argparse
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
from math import atan2, ceil, degrees, dist, floor, inf, pi, sqrt
from pathlib import Path
import re


@dataclass(frozen=True)
class Scenario:
    size: int
    start: tuple[int, int]
    goal: tuple[int, int]
    actions: tuple[tuple[int, int], ...]
    obstacles: frozenset[tuple[int, int]]
    occupied: frozenset[tuple[int, int]]
    collision_samples_per_cell: float
    clearance_samples_per_cell: float
    turn_threshold: float

    def inside(self, point):
        return all(1 <= value <= self.size for value in point)


def load_scenario(source_path):
    source = source_path.read_text(encoding='utf-8-sig')

    def extract(pattern, name):
        match = re.search(pattern, source, flags=re.M)
        if match is None:
            raise ValueError(f'Missing {name} in the supplied MATLAB source.')
        return match[1]

    def scalar(name):
        raw = extract(rf'^\s*{name}\s*=\s*([\d.]+)\s*;', name)
        return float(raw)

    def matrix(name):
        raw = extract(rf'^\s*{name}\s*=\s*\[([\d\s.;-]+)\]\s*;', name)
        return tuple(tuple(map(int, row.split())) for row in raw.replace('...', '').split(';'))

    size = int(scalar('N'))
    start, = matrix('startRC')
    goal, = matrix('goalRC')
    actions = matrix('actions')
    obstacles = {(r, c) for x1, x2, y1, y2 in matrix('rectXY')
                 for r in range(y1, y2 + 1) for c in range(x1, x2 + 1)}
    obstacles.difference_update((start, goal))
    radius = scalar('vehicleRadius') + scalar('safetyMargin')
    offsets = range(-ceil(radius), ceil(radius) + 1)
    occupied = {(r + dr, c + dc) for r, c in obstacles for dr in offsets for dc in offsets
                if dr * dr + dc * dc <= (radius + 1e-9) ** 2
                and 1 <= r + dr <= size and 1 <= c + dc <= size}
    occupied.difference_update((start, goal))
    sample_expr = r'[^\n]*\n(?:(?!^function)[\s\S])*?ceil\(norm\(b-a\)\*([\d.]+)\)'
    collision = float(extract(r'^function tf = segmentSafe' + sample_expr, 'collision sampling rate'))
    clearance = float(extract(r'^function d = segmentClearance' + sample_expr, 'clearance sampling rate'))
    threshold = float(extract(r'^\s*if da>([\d.eE+-]+)\s*,\s*n=n\+1', 'turn threshold'))
    return Scenario(size, start, goal, actions, frozenset(obstacles), frozenset(occupied),
                    collision, clearance, threshold)


def samples(start, end, samples_per_cell):
    steps = max(2, ceil(dist(start, end) * samples_per_cell))
    ar, ac = start
    br, bc = end
    for index in range(steps + 1):
        yield ar + (br - ar) * index / steps, ac + (bc - ac) * index / steps


def segment_is_free(start, end, scenario):
    for row, col in samples(start, end, scenario.collision_samples_per_cell):
        # MATLAB rounds positive half-grid values up.
        cell = floor(row + 0.5), floor(col + 0.5)
        if not scenario.inside(cell) or cell in scenario.occupied:
            return False
    return True


def neighbors(point, scenario):
    row, col = point
    for dr, dc in scenario.actions:
        nxt = row + dr, col + dc
        if not scenario.inside(nxt) or nxt in scenario.occupied:
            continue
        if dr and dc and ((row + dr, col) in scenario.occupied or (row, col + dc) in scenario.occupied):
            continue
        yield nxt


def search(scenario, any_angle):
    def estimate(point):
        if any_angle:
            return dist(point, scenario.goal)
        short, long = sorted(abs(a - b) for a, b in zip(point, scenario.goal))
        return long - short + sqrt(2) * short

    start = scenario.start
    cost = {start: 0.0}
    parents = {start: start}
    closed = set()
    frontier = [(estimate(start), estimate(start), start[1], start[0])]
    while frontier:
        _, _, col, row = heappop(frontier)
        current = row, col
        if current in closed:
            continue
        if current == scenario.goal:
            path = [current]
            while path[-1] != start:
                path.append(parents[path[-1]])
            return path[::-1]
        closed.add(current)
        for nxt in neighbors(current, scenario):
            if nxt in closed:
                continue
            parent = current
            if any_angle and segment_is_free(parents[current], nxt, scenario):
                parent = parents[current]
            candidate = cost[parent] + dist(parent, nxt)
            if candidate + 1e-10 >= cost.get(nxt, inf):
                continue
            cost[nxt] = candidate
            parents[nxt] = parent
            remaining = estimate(nxt)
            heappush(frontier, (candidate + remaining, remaining, nxt[1], nxt[0]))
    raise ValueError('The inflated grid has no feasible route.')


def evaluate(path, scenario):
    if path[0] != scenario.start or path[-1] != scenario.goal:
        raise ValueError('The path endpoints do not match the source simulation.')
    segments = list(pairwise(path))
    if not all(segment_is_free(a, b, scenario) for a, b in segments):
        raise ValueError('A segment fails the source simulation collision rule.')
    headings = [atan2(a[0] - b[0], b[1] - a[1]) for a, b in segments]
    turns = [abs((b - a + pi) % (2 * pi) - pi) for a, b in pairwise(headings)]
    minimum = min((dist(point, obstacle) for a, b in segments
                   for point in samples(a, b, scenario.clearance_samples_per_cell)
                   for obstacle in scenario.obstacles), default=inf)
    return (sum(dist(a, b) for a, b in segments),
            sum(turn > scenario.turn_threshold for turn in turns),
            degrees(sum(turns)), degrees(max(turns, default=0)), minimum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matlab_source', type=Path)
    args = parser.parse_args()
    scenario = load_scenario(args.matlab_source)
    print(f'Grid: {scenario.size}x{scenario.size}, {len(scenario.obstacles)} obstacle cells, '
          f'{len(scenario.occupied)} occupied cells after inflation')
    for label, any_angle in (('A*', False), ('Basic Theta*', True)):
        path = search(scenario, any_angle)
        length, turns, angle_sum, angle_max, clearance = evaluate(path, scenario)
        print(f'{label}: length={length:.3f}, turns={turns}, total_turn={angle_sum:.1f} deg, '
              f'max_turn={angle_max:.1f} deg, min_clearance={clearance:.4f}, valid=1')
        print(f'  path (row, column): {path}')


if __name__ == '__main__':
    main()
