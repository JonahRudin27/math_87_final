% TUFTS_ASSIGN  Simulate students, then reassign classrooms to cut walking between classes.
% Needs Optimization Toolbox (linprog). Run from the folder holding the CSVs made by prep_data.py.
% Class meeting times stay as in Fall 2026; only rooms change.
clear; clc
N        = 1000;    % students per simulated cohort
K        = 4;       % courses per student, from their major's requirement list
nTrain   = 20;      % cohorts averaged when optimizing (guards against fitting one random draw)
maxSweep = 30;
stayPut  = 0.01;    % seconds; tiny penalty so classes are not moved for no gain

%% Load
W  = readmatrix('walk_s.csv');            % W(i,j) = seconds from building i to building j
R  = readtable('rooms.csv', 'Delimiter', ',');
M  = readtable('meetings.csv');
S  = readtable('section_meetings.csv');
Mj = readtable('majors.csv', 'Delimiter', ',');
E  = readtable('eligible.csv');
L  = readtable('meeting_labels.csv', 'Delimiter', ',');

nM = height(M);  nR = height(R);
days = logical([M.mo M.tu M.we M.th M.fr]);
st = M.start_min;  en = M.end_min;
O  = (st < en.') & (st.' < en) & (double(days)*double(days).' > 0);   % O(i,j): meetings clash

%% Simulate students
rng(1);   trips     = simulateTrips(nTrain, N, K, S, Mj, E, O, days, st);
rng(101); testTrips = simulateTrips(1,      N, K, S, Mj, E, O, days, st);   % never used to optimize

%% Optimize: one meeting-time pattern at a time, each solved exactly with linprog
b     = R.b;                       % building of each room
cap   = R.capacity;
gen   = R.general == 1;            % rooms that ordinary classes may use
sz    = M.class_size;
mov   = find(M.movable == 1);
room  = M.room_id;                 % start from the real Fall 2026 assignment (feasible)
room0 = room;

G = findgroups(st(mov), en(mov), M.mo(mov), M.tu(mov), M.we(mov), M.th(mov), M.fr(mov));
nG = max(G);
opts = optimoptions('linprog', 'Algorithm', 'dual-simplex', 'Display', 'none');
history = walkMinutes(trips, W, b, room, N);

for sweep = 1:maxSweep
    nChanged = 0;
    for g = randperm(nG)
        P  = mov(G == g);                    % meetings sharing exactly these days and times
        nP = numel(P);
        % C(p,r): walking cost of putting meeting P(p) in room r, all other classes held fixed
        C = full(trips(P,:) * W(b, b(room)).' + trips(:,P).' * W(b(room), b));
        C = C + stayPut * ((1:nR) ~= room(P));
        % rooms already taken by a clashing class outside this group
        other = true(nM,1);  other(P) = false;
        busy = false(1,nR);  busy(room(other & O(:,P(1)))) = true;
        ok = (cap.' >= sz(P)) & gen.' & ~busy;
        ok(sub2ind(size(ok), (1:nP).', room(P))) = true;     % current room is always allowed

        [p, r] = find(ok);  p = p(:);  r = r(:);  nv = numel(p);
        f   = C(sub2ind(size(C), p, r));
        Aeq = sparse(p, 1:nv, 1, nP, nv);   beq = ones(nP,1);   % each class gets one room
        A   = sparse(r, 1:nv, 1, nR, nv);   bub = ones(nR,1);   % each room holds at most one
        [x, ~, flag] = linprog(f, A, bub, Aeq, beq, zeros(nv,1), ones(nv,1), opts);
        assert(flag == 1, 'linprog failed on group %d (exit flag %d)', g, flag)
        assert(all(abs(x - round(x)) < 1e-6), 'fractional solution')

        sel = x > 0.5;
        new = room;  new(P(p(sel))) = r(sel);
        nChanged = nChanged + nnz(new ~= room);
        room = new;
    end
    history(end+1) = walkMinutes(trips, W, b, room, N); %#ok<SAGROW>
    fprintf('sweep %2d: %.2f walking min per student per week, %d classes moved\n', sweep, history(end), nChanged)
    if nChanged == 0, break, end
end

%% Check and report
assert(all(cap(room(mov)) >= sz(mov)), 'a class does not fit its room')
for i = find(room ~= room0).'
    clash = O(:,i);  clash(i) = false;
    assert(~any(room(clash) == room(i)), 'double booking at meeting %d', i)
end
before = walkMinutes(testTrips, W, b, room0, N);
after  = walkMinutes(testTrips, W, b, room,  N);
fprintf('\nUnseen cohort: %.2f -> %.2f min per student per week (%.1f%% less)\n', before, after, 100*(1 - after/before))

out = table(L.classes, M.start_min, M.end_min, M.mo, M.tu, M.we, M.th, M.fr, M.class_size, L.estimated_size, ...
    R.room(room0), R.room(room), room ~= room0, 'VariableNames', ...
    {'classes','start_min','end_min','mo','tu','we','th','fr','class_size','size_is_estimate','old_room','new_room','moved'});
writetable(out, 'assignment.csv')
figure; plot(0:numel(history)-1, history, '-o'); grid on
xlabel('sweep'); ylabel('walking minutes per student per week (training cohorts)')

%% Local functions
function trips = simulateTrips(nCohorts, N, K, S, Mj, E, O, days, st)
% trips(a,b) = average number of walks per week, per cohort, from meeting a straight to meeting b
    nS = max(S.section_id);  nM = numel(st);
    secMeet   = accumarray(S.section_id, S.meet_id, [nS 1], @(v) {v});
    secCourse = accumarray(S.section_id, S.course_id, [nS 1], @max);
    secSeats  = accumarray(S.section_id, S.enr, [nS 1], @max);
    pMajor = cumsum(Mj.weight) / sum(Mj.weight);        % majors in proportion to 2024-25 degrees
    pool = cell(height(Mj),1);
    for j = 1:height(Mj)
        pool{j} = find(ismember(secCourse, E.course_id(E.major_id == Mj.major_id(j))));
    end
    from = zeros(nCohorts*N*K*5, 1);  to = from;  n = 0;  short = 0;
    for c = 1:nCohorts
        taken = zeros(nS,1);
        for s = 1:N
            j = find(rand <= pMajor, 1);
            q = pool{j}(taken(pool{j}) < secSeats(pool{j}));
            % random order, popular sections more likely to come first
            [~, order] = sort(rand(numel(q),1) .^ (1 ./ secSeats(q)), 'descend');
            mine = [];  courses = [];
            for i = q(order).'
                m = secMeet{i};
                if ismember(secCourse(i), courses) || any(O(m,mine), 'all'), continue, end
                mine = [mine; m];  courses(end+1) = secCourse(i);  taken(i) = taken(i) + 1; %#ok<AGROW>
                if numel(courses) == K, break, end
            end
            short = short + (numel(courses) < K);
            for d = 1:5
                today = mine(days(mine,d));
                if numel(today) < 2, continue, end
                [~, k] = sort(st(today));  today = today(k);
                len = numel(today) - 1;
                from(n+1:n+len) = today(1:end-1);  to(n+1:n+len) = today(2:end);  n = n + len;
            end
        end
    end
    if short > 0, warning('%d simulated students got fewer than %d courses', short, K), end
    trips = sparse(from(1:n), to(1:n), 1/nCohorts, nM, nM);
end

function m = walkMinutes(trips, W, b, room, N)
    [i, j, v] = find(trips);
    t = W(sub2ind(size(W), b(room(i)), b(room(j))));
    m = sum(v(:) .* t(:)) / 60 / N;
end
