function results = test_random_input_chip_propagation()
%TEST_RANDOM_INPUT_CHIP_PROPAGATION Visualize one random sample in the chip.
% The 1-by-num_waveguides input is generated directly with rand. Free-space
% segments are advanced with small, same-sign exp(+1i*beta*dz) modal steps.
% The with-scatter and without-scatter cases share the exact same input,
% thermal powers, modes, and plotting scale.

um = 1e-6;
cfg = default_config();
cfg.save_results = false;

% Longitudinal resolution and transverse plotting resolution. The full
% transverse grid is retained for propagation and all phase screens.
propagation_step = 0.1 * um;
plot_x_stride = 4;
reconstruction_chunk_size = 128;

rng(cfg.random_seed, 'twister');
dx = cfg.simulation_width / (cfg.num_x + 1);
x = -cfg.simulation_width/2 + (1:cfg.num_x) .* dx;

% The requested test input: one real-valued rand sample with one value per
% input port. These values directly weight the existing Gaussian inputs.
random_input = rand(1, cfg.input.num_waveguides);
input_field = build_random_input_field(random_input, x, cfg);

% Keep the existing scattering construction unchanged. The no-scatter trace
% skips these same phase factors rather than constructing another device.
scatter_phase_profile = zeros(cfg.scatter.num_layers, cfg.num_x, ...
    cfg.compute.precision);
for layer = 1:cfg.scatter.num_layers
    scatter_phase_profile(layer, :) = cast(build_scatter_phase(x, cfg), ...
        cfg.compute.precision);
end
cfg.scatter.scatter_phase_profile = scatter_phase_profile;

% Use one seeded initial-power realization from the same range as main.m.
thermal_power_cpu = cast((rand(cfg.thermal.num_rows, ...
    cfg.thermal.num_columns) .* 2 - 1) .* 0.1 + 0.5, ...
    cfg.compute.precision);

% prepare_simulation expects train/test fields and labels. The visualization
% uses the same single sample for both placeholders and never calls the loss.
cfg.input.input_field_train = input_field;
cfg.input.input_field_test = input_field;
cfg.data.data_y_train = 1;
cfg.data.data_y_test = 1;

fprintf('Preparing reference-modal propagation for visualization...\n');
runtime = prepare_simulation(cfg);
fprintf('Backend: %s; modes: %d; We: %.6f um; dz <= %.3f um.\n', ...
    runtime.device_name, runtime.propagation.num_modes, ...
    runtime.propagation.effective_mode_width/um, propagation_step/um);

thermal_power = cast(thermal_power_cpu, runtime.precision);
if runtime.use_gpu
    thermal_power = gpuArray(thermal_power);
end

plot_indices = unique([1:plot_x_stride:cfg.num_x, cfg.num_x]);
x_plot = x(plot_indices);

[z_with_scatter, intensity_with_scatter, component_positions] = ...
    trace_one_case(runtime, thermal_power, propagation_step, ...
    plot_indices, reconstruction_chunk_size, true, cfg);
[z_without_scatter, intensity_without_scatter] = ...
    trace_one_case(runtime, thermal_power, propagation_step, ...
    plot_indices, reconstruction_chunk_size, false, cfg);

assert(numel(z_with_scatter) == numel(z_without_scatter) && ...
    max(abs(z_with_scatter - z_without_scatter)) < eps(max(z_with_scatter)), ...
    'The paired traces do not share the same longitudinal sampling grid.');

peak_intensity = max(max(intensity_with_scatter, [], 'all'), ...
    max(intensity_without_scatter, [], 'all'));
assert(peak_intensity > 0, 'The propagated field has zero intensity.');
display_floor = 1e-4;
with_scatter_db = 10 .* log10(max( ...
    intensity_with_scatter ./ peak_intensity, display_floor));
without_scatter_db = 10 .* log10(max( ...
    intensity_without_scatter ./ peak_intensity, display_floor));

figure_handle = figure('Color', 'w', 'Name', ...
    'Random-input chip propagation', 'Position', [100, 100, 1200, 620]);
layout = tiledlayout(1, 2, 'TileSpacing', 'compact', ...
    'Padding', 'compact');

axis_with = nexttile(layout);
imagesc(axis_with, x_plot/um, z_with_scatter/um, with_scatter_db);
format_propagation_axis(axis_with, component_positions, um, ...
    'With scattering');

axis_without = nexttile(layout);
imagesc(axis_without, x_plot/um, z_without_scatter/um, without_scatter_db);
format_propagation_axis(axis_without, component_positions, um, ...
    'Without scattering');

colormap(figure_handle, turbo(256));
color_limits = [10*log10(display_floor), 0];
clim(axis_with, color_limits);
clim(axis_without, color_limits);
colorbar_handle = colorbar(axis_without);
colorbar_handle.Label.String = 'Shared normalized intensity (dB)';
title(layout, sprintf(['Random 1x%d input, reference modes, ' ...
    'dz <= %.3f um'], cfg.input.num_waveguides, ...
    propagation_step/um));

figure_file = fullfile(fileparts(mfilename('fullpath')), ...
    'random_input_chip_propagation.png');
exportgraphics(figure_handle, figure_file, 'Resolution', 200);
fprintf('Saved propagation comparison to %s\n', figure_file);

results.random_input = random_input;
results.thermal_power = double(thermal_power_cpu);
results.x = x_plot;
results.z = z_with_scatter;
results.intensity_with_scatter = intensity_with_scatter;
results.intensity_without_scatter = intensity_without_scatter;
results.component_positions = component_positions;
results.figure_file = figure_file;
end


function field = build_random_input_field(random_input, x, cfg)
num_waveguides = cfg.input.num_waveguides;
assert(isequal(size(random_input), [1, num_waveguides]), ...
    'The random input must have one value per input waveguide.');

channel_width = cfg.effective_width / num_waveguides;
centers = -cfg.effective_width/2 + channel_width/2 + ...
    (0:num_waveguides-1) .* channel_width;
gaussian_envelopes = zeros(num_waveguides, numel(x), ...
    cfg.compute.precision);
for waveguide = 1:num_waveguides
    gaussian_envelopes(waveguide, :) = cast(exp(-((x - ...
        centers(waveguide)) ./ cfg.input.gaussian_waist).^2), ...
        cfg.compute.precision);
end
field = cast(random_input, cfg.compute.precision) * gaussian_envelopes;
end


function [z_positions, intensity, positions] = trace_one_case( ...
        runtime, thermal_power, maximum_step, plot_indices, ...
        reconstruction_chunk_size, scatter_enabled, cfg)
% Advance modal coefficients at every small step. A full-width field is only
% reconstructed where a physical phase screen must be applied.

propagation = runtime.propagation;
mode_fields = propagation.mode_fields;
plot_mode_fields = mode_fields(plot_indices, :);
field = runtime.input_field_test;
dx = propagation.dx;
assert(maximum_step > 0 && reconstruction_chunk_size >= 1, ...
    'The propagation step and reconstruction chunk size must be positive.');

beta = cast(propagation.longitudinal_wavenumber, runtime.precision);
if runtime.use_gpu
    beta = gpuArray(beta);
end
beta = beta(:).';

num_scatter_layers = size(runtime.scatter_phase_factor, 1);
num_thermal_columns = size(thermal_power, 2);
assert(num_scatter_layers >= 1 && num_thermal_columns >= 1, ...
    'The visualization requires at least one scatter and one thermal layer.');

segment_distances = [cfg.input.distance_to_first_scatter, ...
    repmat(cfg.scatter.layer_spacing, 1, num_scatter_layers-1), ...
    cfg.scatter.distance_to_thermal, ...
    repmat(cfg.thermal.column_spacing, 1, num_thermal_columns-1), ...
    cfg.thermal.distance_to_output];
num_steps = sum(ceil(segment_distances ./ maximum_step));

intensity = zeros(num_steps + 1, numel(plot_indices), ...
    'like', real(field));
z_positions = zeros(num_steps + 1, 1);
record_index = 1;
current_z = 0;
intensity(record_index, :) = abs(field(:, plot_indices)).^2;

positions.scatter = cfg.input.distance_to_first_scatter + ...
    (0:num_scatter_layers-1) .* cfg.scatter.layer_spacing;
first_thermal = positions.scatter(end) + cfg.scatter.distance_to_thermal;
positions.thermal = first_thermal + ...
    (0:num_thermal_columns-1) .* cfg.thermal.column_spacing;
positions.output = positions.thermal(end) + cfg.thermal.distance_to_output;

advance_segment(cfg.input.distance_to_first_scatter);
for layer = 1:num_scatter_layers
    if scatter_enabled
        field = field .* runtime.scatter_phase_factor(layer, :);
    end
    if layer < num_scatter_layers
        advance_segment(cfg.scatter.layer_spacing);
    else
        advance_segment(cfg.scatter.distance_to_thermal);
    end
end

for column = 1:num_thermal_columns
    phase_profile = build_thermal_phase(thermal_power(:, column), ...
        runtime.thermal_basis, runtime.thermal_max_phase);
    field = field .* exp(1i .* phase_profile);
    if column < num_thermal_columns
        advance_segment(cfg.thermal.column_spacing);
    else
        advance_segment(cfg.thermal.distance_to_output);
    end
end

assert(record_index == num_steps + 1, ...
    'The trace preallocation and actual small-step count disagree.');
z_positions = z_positions(1:record_index);
intensity = intensity(1:record_index, :);
if isa(intensity, 'gpuArray')
    intensity = gather(intensity);
end

    function advance_segment(distance)
        if distance == 0
            return;
        end
        steps_in_segment = ceil(distance / maximum_step);
        step_length = distance / steps_in_segment;
        current_coefficients = (field * conj(mode_fields)) .* dx;
        step_on_device = cast(step_length, 'like', field);
        single_step_phase = exp(1i .* beta .* step_on_device);
        segment_start = current_z;

        % Reconstruct several adjacent small-step planes in one matrix
        % multiplication. cumprod explicitly accumulates the same
        % exp(+1i*beta*step_length) factor at every step; batching only removes
        % MATLAB/GPU reconstruction-call overhead and never uses a long-step
        % propagation factor.
        for chunk_start = 1:reconstruction_chunk_size:steps_in_segment
            chunk_stop = min(chunk_start + reconstruction_chunk_size - 1, ...
                steps_in_segment);
            step_indices = (chunk_start:chunk_stop).';
            steps_in_chunk = numel(step_indices);
            phase_by_step = cumprod(repmat(single_step_phase, ...
                steps_in_chunk, 1), 1);
            propagated_coefficients = phase_by_step .* current_coefficients;
            sampled_field = propagated_coefficients * plot_mode_fields.';

            destination = record_index + (1:numel(step_indices));
            intensity(destination, :) = abs(sampled_field).^2;
            z_positions(destination) = segment_start + ...
                step_indices .* step_length;
            record_index = destination(end);
            current_coefficients = propagated_coefficients(end, :);
        end
        current_z = segment_start + distance;
        field = current_coefficients * mode_fields.';
    end
end


function format_propagation_axis(axis_handle, positions, um, plot_title)
axis(axis_handle, 'xy');
axis(axis_handle, 'tight');
xlabel(axis_handle, 'Transverse position x (\mum)');
ylabel(axis_handle, 'Propagation distance z (\mum)');
title(axis_handle, plot_title);
hold(axis_handle, 'on');
for index = 1:numel(positions.scatter)
    yline(axis_handle, positions.scatter(index)/um, 'w--', ...
        'LineWidth', 0.8);
end
for index = 1:numel(positions.thermal)
    yline(axis_handle, positions.thermal(index)/um, 'm-.', ...
        'LineWidth', 1.0);
end
yline(axis_handle, positions.output/um, 'w-', 'LineWidth', 1.0);
hold(axis_handle, 'off');
end
