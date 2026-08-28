function test_scatter_phase_profile()
%TEST_SCATTER_PHASE_PROFILE Verify random-walk plateaus and smooth boundaries.

cfg = default_config();
cfg.compute.precision = 'double';
cfg.effective_width = 10e-6;
cfg.simulation_width = 12e-6;
cfg.num_x = 12000 - 1;
cfg.scatter.period = 0.5e-6;
cfg.scatter.delta_phase_max = pi/2;
cfg.scatter.gaussian_smoothing_sigma = 0.1e-6;
cfg.scatter.gaussian_truncation_sigma = 4;

dx = cfg.simulation_width / (cfg.num_x + 1);
x = -cfg.simulation_width/2 + (1:cfg.num_x) .* dx;
rng(7, 'twister');
[profile, element_phase, phase_increment] = build_scatter_phase(x, cfg);

assert(abs(element_phase(1) - phase_increment(1)) < 1e-12, ...
    'The first element must be the first random increment from zero phase.');
assert(all(abs(phase_increment) <= ...
    cfg.scatter.delta_phase_max + eps), ...
    'A random-walk increment exceeds delta_phase_max.');
assert(max(abs(diff(element_phase) - phase_increment(2:end))) < 1e-12, ...
    'The element phases do not follow the generated random walk.');

num_elements = numel(element_phase);
kernel_extent = cfg.scatter.gaussian_smoothing_sigma .* ...
    cfg.scatter.gaussian_truncation_sigma;
left_outside = x < -cfg.effective_width/2 - kernel_extent;
assert(max(abs(profile(left_outside))) < 1e-12, ...
    'The far-left background phase must be zero.');
right_outside = x > cfg.effective_width/2 + kernel_extent;
right_background = 2*pi .* round(element_phase(end) ./ (2*pi));
assert(max(abs(profile(right_outside) - right_background)) < 1e-12, ...
    'The far-right background must be the nearest 2*pi phase branch.');
assert(abs(right_background - element_phase(end)) <= pi + eps, ...
    'The last plateau-to-background change must not exceed pi.');
outside = left_outside | right_outside;
assert(max(abs(exp(1i .* profile(outside)) - 1)) < ...
    1e-12, 'Both background phase factors must equal one.');

% At this grid resolution the Gaussian response must remove abrupt single-
% sample phase jumps. The bound is intentionally loose relative to the
% theoretical derivative of a pi/2 step smoothed with sigma = 0.1 um.
assert(max(abs(diff(profile))) < 0.1, ...
    'The Gaussian-smoothed phase still contains an abrupt adjacent jump.');

cfg.scatter.enable = false;
disabled_profile = build_scatter_phase(x, cfg);
assert(all(disabled_profile == 0), ...
    'Disabling the scattering layer must produce a zero phase profile.');

fprintf(['Scatter profile checks passed: %d unwrapped random-walk elements, ' ...
    'Gaussian sigma %.3g um.\n'], num_elements, ...
    cfg.scatter.gaussian_smoothing_sigma * 1e6);
end
