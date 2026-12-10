function [results, figureHandle] = UGV_baseline_comparison(sourceFile)
%UGV_BASELINE_COMPARISON A* and Basic Theta* on the manuscript's UGV grid.
%   [RESULTS, FIGUREHANDLE] = UGV_BASELINE_COMPARISON() reads the original
%   simulation file from the same folder and opens a path comparison figure.
%   Pass a source filename to use a different location. Paths are returned
%   as [row, column] pairs. Metrics are in cells and degrees. No extra
%   MATLAB toolbox is required.

    if nargin == 0
        sourceFile = fullfile(fileparts(mfilename('fullpath')), ...
            'UGV_HQQL_AdaptiveAPF_Final_Figure.m');
    end
    if exist(sourceFile, 'file') ~= 2
        error('UGV:SourceNotFound', 'Cannot find the original MATLAB file: %s', sourceFile);
    end
    scene = readScenario(fileread(sourceFile));

    names = {'A*', 'Basic Theta*'};
    fprintf('Grid: %d x %d. Obstacle cells: %d. After inflation: %d.\n', ...
        scene.side, scene.side, nnz(scene.obstacles), nnz(scene.occupied));
    for k = 1:numel(names)
        path = searchGrid(scene, k == 2);
        metrics = evaluatePath(path, scene);
        metrics.method = names{k};
        metrics.path = path;
        if k == 1
            results = repmat(metrics, 1, numel(names));
        end
        results(k) = metrics;
        fprintf(['%s: length=%.3f, turns=%d, total_turn=%.1f deg, ' ...
                 'max_turn=%.1f deg, min_clearance=%.4f, valid=%d\n'], ...
            metrics.method, metrics.length, metrics.turnCount, ...
            metrics.totalTurnDeg, metrics.maxTurnDeg, metrics.minClearance, metrics.valid);
        fprintf('  Path [row, column]:\n');
        disp(path);
    end
    figureHandle = plotComparison(scene, results);
end

function fig = plotComparison(scene, results)
    % The original simulation uses column on the x-axis and row on the y-axis.
    map = double(scene.occupied);
    map(scene.obstacles) = 2;
    mapColors = [1.00 1.00 1.00; 0.83 0.87 0.91; 0.22 0.24 0.28];

    fig = figure('Name', 'UGV path comparison', 'NumberTitle', 'off', ...
        'Color', 'w', 'Position', [100 100 880 590]);
    ax = axes('Parent', fig);
    imagesc(ax, map);
    colormap(ax, mapColors);
    caxis(ax, [-0.5 2.5]);
    axis(ax, 'image');
    set(ax, 'YDir', 'normal', 'Layer', 'top', ...
        'XTick', 1:2:scene.side, 'YTick', 1:2:scene.side);
    grid(ax, 'on');
    hold(ax, 'on');

    aStar = plot(ax, results(1).path(:, 2), results(1).path(:, 1), '-o', ...
        'Color', [0.10 0.32 0.70], 'LineWidth', 1.7, 'MarkerSize', 3);
    thetaStar = plot(ax, results(2).path(:, 2), results(2).path(:, 1), '--s', ...
        'Color', [0.76 0.23 0.07], 'LineWidth', 2.0, 'MarkerSize', 5, ...
        'MarkerFaceColor', 'w');
    startMarker = plot(ax, scene.start(2), scene.start(1), 'o', ...
        'Color', [0.12 0.36 0.23], 'MarkerFaceColor', [0.34 0.72 0.51], 'MarkerSize', 8);
    goalMarker = plot(ax, scene.goal(2), scene.goal(1), 'p', ...
        'Color', [0.52 0.30 0.05], 'MarkerFaceColor', [0.98 0.73 0.26], 'MarkerSize', 11);
    % Proxy markers label the two occupied cell types without drawing extra cells.
    obstacles = plot(ax, NaN, NaN, 's', 'Color', mapColors(3, :), ...
        'MarkerFaceColor', mapColors(3, :), 'MarkerSize', 7);
    inflated = plot(ax, NaN, NaN, 's', 'Color', mapColors(2, :), ...
        'MarkerFaceColor', mapColors(2, :), 'MarkerSize', 7);

    xlabel(ax, 'Grid column');
    ylabel(ax, 'Grid row');
    title(ax, 'A* and Basic Theta* paths');
    legend(ax, [aStar, thetaStar, startMarker, goalMarker, obstacles, inflated], ...
        {sprintf('A* (%.3f cells, %d turns)', results(1).length, results(1).turnCount), ...
         sprintf('Basic Theta* (%.3f cells, %d turns)', results(2).length, results(2).turnCount), ...
         'Start', 'Goal', 'Original obstacle', 'Inflated area'}, ...
        'Location', 'eastoutside', 'Interpreter', 'none');
    hold(ax, 'off');
    drawnow;
end

function scene = readScenario(source)
    scene.side = readScalar(source, 'N');
    scene.start = readMatrix(source, 'startRC', 2);
    scene.goal = readMatrix(source, 'goalRC', 2);
    scene.actions = readMatrix(source, 'actions', 2);
    rectangles = readMatrix(source, 'rectXY', 4);
    radius = readScalar(source, 'vehicleRadius') + readScalar(source, 'safetyMargin');
    scene.collisionRate = readSamplingRate(source, 'segmentSafe');
    scene.clearanceRate = readSamplingRate(source, 'segmentClearance');
    scene.turnThreshold = str2double(readToken(source, ...
        '^\s*if\s+da\s*>\s*([0-9.eE+-]+)\s*,\s*n\s*=\s*n\+1', 'turn threshold'));

    if scene.side < 1 || scene.side ~= fix(scene.side) || radius < 0 || ...
            size(scene.start, 1) ~= 1 || size(scene.goal, 1) ~= 1 || ...
            isequal(scene.start, scene.goal) || ...
            any([scene.start, scene.goal] < 1) || any([scene.start, scene.goal] > scene.side) || ...
            any(rectangles(:) < 1 | rectangles(:) > scene.side) || ...
            any(rectangles(:, 1) > rectangles(:, 2) | rectangles(:, 3) > rectangles(:, 4)) || ...
            size(scene.actions, 1) ~= 8 || any(abs(scene.actions(:)) > 1) || ...
            any(all(scene.actions == 0, 2)) || size(unique(scene.actions, 'rows'), 1) ~= 8 || ...
            any(~isfinite([scene.collisionRate, scene.clearanceRate, scene.turnThreshold])) || ...
            scene.collisionRate <= 0 || scene.clearanceRate <= 0 || scene.turnThreshold < 0
        error('UGV:InvalidScenario', 'Invalid grid, endpoints, actions, or metric settings.');
    end

    scene.obstacles = false(scene.side);
    for k = 1:size(rectangles, 1)
        rect = rectangles(k, :);  % [minimum column, maximum column, minimum row, maximum row]
        scene.obstacles(rect(3):rect(4), rect(1):rect(2)) = true;
    end
    scene.obstacles(scene.start(1), scene.start(2)) = false;
    scene.obstacles(scene.goal(1), scene.goal(2)) = false;
    scene.occupied = inflateObstacles(scene.obstacles, radius);
    scene.occupied(scene.start(1), scene.start(2)) = false;
    scene.occupied(scene.goal(1), scene.goal(2)) = false;
end

function value = readScalar(source, name)
    pattern = ['^[ \t]*', name, '\s*=\s*([0-9.eE+-]+)\s*;'];
    value = str2double(readToken(source, pattern, name));
    if ~isfinite(value)
        error('UGV:InvalidParameter', 'Invalid numeric value for %s.', name);
    end
end

function matrix = readMatrix(source, name, width)
    body = readToken(source, ['^[ \t]*', name, '\s*=\s*\[([^\]]+)\]\s*;'], name);
    body = regexprep(body, '%[^\r\n]*', '');
    body = strrep(body, '...', '');
    rows = regexp(strtrim(body), '\s*;\s*', 'split');
    matrix = zeros(numel(rows), width);
    for k = 1:numel(rows)
        [values, count, ~, next] = sscanf(strtrim(rows{k}), '%f');
        if count ~= width || next <= numel(strtrim(rows{k})) || ...
                any(~isfinite(values) | values ~= fix(values))
            error('UGV:InvalidParameter', '%s must have %d integers per row.', name, width);
        end
        matrix(k, :) = values.';
    end
end

function rate = readSamplingRate(source, name)
    functionPattern = ['^function[^\r\n]*=\s*', name, '\([^\r\n]*\)[^\r\n]*' ...
        '\r?\n((?:(?!^function)[\s\S])*)'];
    body = readToken(source, functionPattern, name);
    rate = str2double(readToken(body, 'ceil\(norm\(b-a\)\*([0-9.]+)\)', name));
end

function value = readToken(source, pattern, name)
    match = regexp(source, pattern, 'lineanchors', 'tokens', 'once');
    if isempty(match)
        error('UGV:MissingParameter', 'Could not read %s from the original MATLAB file.', name);
    end
    value = match{1};
end

function occupied = inflateObstacles(obstacles, radius)
    occupied = obstacles;
    [rows, cols] = find(obstacles);
    reach = ceil(radius);
    for dr = -reach:reach
        for dc = -reach:reach
            if hypot(dr, dc) > radius + 1e-9
                continue;
            end
            r = rows + dr;
            c = cols + dc;
            inside = r >= 1 & r <= size(occupied, 1) & c >= 1 & c <= size(occupied, 2);
            occupied(sub2ind(size(occupied), r(inside), c(inside))) = true;
        end
    end
end

function path = searchGrid(scene, anyAngle)
    shape = size(scene.occupied);
    [rows, cols] = ndgrid(1:shape(1), 1:shape(2));
    dr = abs(rows - scene.goal(1));
    dc = abs(cols - scene.goal(2));
    if anyAngle
        remaining = sqrt(dr.^2 + dc.^2);
    else
        remaining = max(dr, dc) - min(dr, dc) + sqrt(2) * min(dr, dc);
    end

    startId = sub2ind(shape, scene.start(1), scene.start(2));
    goalId = sub2ind(shape, scene.goal(1), scene.goal(2));
    cost = inf(shape);
    parent = zeros(shape);
    closed = false(shape);
    cost(startId) = 0;
    parent(startId) = startId;

    % The grid is small. Rank the open nodes directly to keep tie-breaking explicit.
    open = startId;
    while ~isempty(open)
        priority = [cost(open) + remaining(open), remaining(open), cols(open), rows(open)];
        [~, order] = sortrows(priority, [1 2 3 4]);
        currentId = open(order(1));
        if currentId == goalId
            route = goalId;
            while route(end) ~= startId
                route(end + 1, 1) = parent(route(end)); %#ok<AGROW>
            end
            route = flipud(route);
            path = [rows(route), cols(route)];
            return;
        end
        closed(currentId) = true;
        current = [rows(currentId), cols(currentId)];
        ancestorId = parent(currentId);
        ancestor = [rows(ancestorId), cols(ancestorId)];
        for k = 1:size(scene.actions, 1)
            move = scene.actions(k, :);
            next = current + move;
            if any(next < 1 | next > scene.side)
                continue;
            end
            nextId = sub2ind(shape, next(1), next(2));
            if closed(nextId) || scene.occupied(nextId)
                continue;
            end
            if all(move ~= 0) && (scene.occupied(next(1), current(2)) || ...
                    scene.occupied(current(1), next(2)))
                continue;  % Same diagonal corner rule as the original Q-learning search.
            end
            predecessorId = currentId;
            predecessor = current;
            if anyAngle && segmentSafe(ancestor, next, scene)
                predecessorId = ancestorId;
                predecessor = ancestor;
            end
            candidate = cost(predecessorId) + sqrt(sum((next - predecessor).^2));
            if candidate + 1e-10 < cost(nextId)
                cost(nextId) = candidate;
                parent(nextId) = predecessorId;
            end
        end
        open = find(isfinite(cost) & ~closed);
    end
    error('UGV:NoRoute', 'No feasible route exists on the inflated grid.');
end

function points = segmentSamples(a, b, rate)
    count = max(2, ceil(norm(b - a) * rate));
    points = zeros(count + 1, 2);
    for k = 0:count
        points(k + 1, :) = a + (b - a) * k / count;
    end
end

function safe = segmentSafe(a, b, scene)
    cells = round(segmentSamples(a, b, scene.collisionRate));
    safe = all(cells(:) >= 1 & cells(:) <= scene.side);
    if safe
        indices = sub2ind(size(scene.occupied), cells(:, 1), cells(:, 2));
        safe = ~any(scene.occupied(indices));
    end
end

function metrics = evaluatePath(path, scene)
    if size(path, 1) < 2 || ~isequal(path(1, :), scene.start) || ~isequal(path(end, :), scene.goal)
        error('UGV:InvalidPath', 'The route endpoints do not match the source scenario.');
    end
    [obsRows, obsCols] = find(scene.obstacles);
    obstacles = [obsRows, obsCols];
    minClearance = inf;
    for k = 1:size(path, 1) - 1
        a = path(k, :);
        b = path(k + 1, :);
        if ~segmentSafe(a, b, scene)
            error('UGV:InvalidPath', 'The path fails the original collision check.');
        end
        points = segmentSamples(a, b, scene.clearanceRate);
        for j = 1:size(points, 1)
            if ~isempty(obstacles)
                distances = sqrt(sum((obstacles - points(j, :)).^2, 2));
                minClearance = min(minClearance, min(distances));
            end
        end
    end
    moves = diff(path, 1, 1);
    headings = atan2(-moves(:, 1), moves(:, 2));
    turns = abs(mod(diff(headings) + pi, 2 * pi) - pi);
    metrics = struct('length', sum(sqrt(sum(moves.^2, 2))), ...
        'turnCount', nnz(turns > scene.turnThreshold), ...
        'totalTurnDeg', sum(turns) * 180 / pi, ...
        'maxTurnDeg', max([0; turns]) * 180 / pi, ...
        'minClearance', minClearance, 'valid', true);
end
