function test_hard_boundary_modal_propagation()
%TEST_HARD_BOUNDARY_MODAL_PROPAGATION Lightweight CPU/GPU numerical checks.

num_x = 511;
width = 40e-6;
wavelength = 1.55e-6;
effective_index = 2.8478;
cladding_index = 1.44;
distance = 50e-6;
dx = width / (num_x + 1);
x = -width/2 + (1:num_x) .* dx;

[mode_fields, longitudinal_wavenumber, mode_index, ...
    transverse_wavenumber, effective_mode_width] = ...
    build_hard_boundary_modes(x, width, wavelength, effective_index, ...
    cladding_index, 'double');
expected_effective_width = width + wavelength/pi / sqrt( ...
    effective_index^2 - cladding_index^2);
reference_mode_num = floor(expected_effective_width * 2 * ...
    effective_index / wavelength - 1);
expected_mode_count = reference_mode_num + 1;
assert(numel(mode_index) == expected_mode_count, ...
    'The explicit mode count does not match the reference formula.');
assert(abs(effective_mode_width - expected_effective_width) < 1e-15, ...
    'The effective mode width does not match the reference formula.');

expected_transverse_wavenumber = mode_index .* pi ./ ...
    expected_effective_width;
expected_beta = sqrt((2*pi*effective_index/wavelength).^2 - ...
    expected_transverse_wavenumber.^2);
relative_beta_error = norm(longitudinal_wavenumber - expected_beta) / ...
    norm(expected_beta);
assert(relative_beta_error < 1e-14, ...
    'The propagation constants do not match calculate_beta.m.');
assert(norm(transverse_wavenumber - expected_transverse_wavenumber) / ...
    norm(expected_transverse_wavenumber) < 1e-14, ...
    'The transverse wavenumbers do not use the reference effective width.');

gram_matrix = mode_fields' * mode_fields .* dx;
orthogonality_error = norm(gram_matrix - eye(expected_mode_count), 'fro') / ...
    sqrt(expected_mode_count);
assert(orthogonality_error < 1e-12, ...
    'The sampled sine-mode fields are not orthonormal.');

mode_number = 7;
single_mode = mode_fields(:, mode_number).';
phase_factor = build_modal_propagation_operator( ...
    longitudinal_wavenumber, distance);
[propagated, modal_coefficients] = hard_boundary_modal_propagate( ...
    single_mode, mode_fields, dx, phase_factor);
expected = single_mode .* phase_factor(mode_number);
relative_mode_error = norm(propagated - expected) / norm(expected);
assert(relative_mode_error < 1e-12, ...
    'The single-mode CPU propagation check failed.');
expected_coefficients = zeros(1, expected_mode_count);
expected_coefficients(mode_number) = phase_factor(mode_number);
coefficient_error = norm(modal_coefficients - expected_coefficients) / ...
    norm(expected_coefficients);
assert(coefficient_error < 1e-12, ...
    'The traditional overlap-integral coefficient check failed.');

fprintf(['CPU reference-modal checks passed: %d modes, beta %.3g, ' ...
    'orthogonality %.3g, coefficient %.3g, propagation %.3g.\n'], ...
    expected_mode_count, relative_beta_error, orthogonality_error, ...
    coefficient_error, relative_mode_error);

try
    has_gpu = gpuDeviceCount > 0;
catch
    has_gpu = false;
end
if has_gpu
    field_gpu = gpuArray(single(single_mode));
    modes_gpu = gpuArray(single(mode_fields));
    factor_gpu = gpuArray(single(phase_factor));
    propagated_gpu = hard_boundary_modal_propagate(field_gpu, modes_gpu, ...
        single(dx), factor_gpu);
    propagated_cpu = hard_boundary_modal_propagate(single(single_mode), ...
        single(mode_fields), single(dx), single(phase_factor));
    relative_gpu_error = norm(double(gather(propagated_gpu)) - ...
        double(propagated_cpu), 'fro') / norm(double(propagated_cpu), 'fro');
    assert(relative_gpu_error < 2e-5, ...
        'The GPU propagation result does not match the CPU result.');
    fprintf('GPU modal check passed (relative error %.3g).\n', ...
        relative_gpu_error);
else
    fprintf('No MATLAB-compatible GPU detected; GPU check skipped.\n');
end

test_output_fundamental_projection();
end

function test_output_fundamental_projection()
% Verify the output definitions using one exact discrete fundamental mode.
num_points = 101;
dx = 1e-6;
local_coordinate = (0:num_points-1).' .* dx;
port_width = (num_points - 1) * dx;
quadrature = dx .* ones(num_points, 1);
quadrature([1, end]) = 0.5 * dx;
mode = sin(pi .* local_coordinate ./ port_width);
mode = mode ./ sqrt(sum(abs(mode).^2 .* quadrature));

output.sample_indices = 1:num_points;
output.block_sum_weights = ones(num_points, 1);
output.fundamental_mode_overlap_weights = mode .* quadrature;

rng(19, 'twister');
[fundamental_energy, block_intensity_sum, perturbed_energy] = ...
    collect_output_energy(mode.', output);
assert(abs(fundamental_energy - 1) < 1e-12, ...
    'The normalized output fundamental must have unit coupled energy.');
expected_intensity_sum = sum(abs(mode).^2);
assert(abs(block_intensity_sum - expected_intensity_sum) < 1e-10, ...
    'The block result is not sum(abs(E_i).^2).');
rng(19, 'twister');
expected_noise = (rand .* 2 - 1) .* 0.03 + 1;
assert(abs(perturbed_energy - fundamental_energy .* expected_noise) < 1e-12, ...
    'The perturbed fundamental energy uses the wrong random multiplier.');

% Equal and opposite fields still contribute two units to pointwise intensity.
cancellation_output.sample_indices = 1:2;
cancellation_output.block_sum_weights = ones(2, 1);
cancellation_output.fundamental_mode_overlap_weights = zeros(2, 1);
[zero_fundamental, opposite_intensity_sum, zero_perturbed] = ...
    collect_output_energy([1, -1], cancellation_output);
assert(zero_fundamental == 0 && opposite_intensity_sum == 2 && ...
    zero_perturbed == 0, ...
    'Pointwise intensity summation incorrectly applied coherent cancellation.');
fprintf('Output fundamental-mode projection check passed.\n');
end
