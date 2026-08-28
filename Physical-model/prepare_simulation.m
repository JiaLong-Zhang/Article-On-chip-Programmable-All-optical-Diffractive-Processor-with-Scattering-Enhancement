function runtime = prepare_simulation(cfg)
%PREPARE_SIMULATION Build CPU/GPU constants and hard-wall modal operators.

validate_config(cfg);
[use_gpu, device_name] = select_compute_backend(cfg.compute);
precision = char(cfg.compute.precision);

dx = cfg.simulation_width / (cfg.num_x + 1);
x_cpu = -cfg.simulation_width/2 + (1:cfg.num_x) * dx;

runtime.use_gpu = use_gpu;
runtime.device_name = device_name;
runtime.precision = precision;
runtime.dx = cast(dx, precision);
runtime.x = to_device(x_cpu, precision, use_gpu);
runtime.input_field_train = to_device( ...
    cfg.input.input_field_train, precision, use_gpu);
runtime.data_y_train = cfg.data.data_y_train;
runtime.input_field_test = to_device( ...
    cfg.input.input_field_test, precision, use_gpu);
runtime.data_y_test = cfg.data.data_y_test;
runtime.thermal_max_phase = to_device( ...
    cfg.thermal.max_phase, precision, use_gpu);

scatter_phase = cast(cfg.scatter.scatter_phase_profile, precision);
scatter_phase_factor = exp(1i .* scatter_phase);
% Preserve the Gaussian response near both effective-region edges. Only the
% far background, beyond the truncated kernel support, is forced to exact 1.
smoothing_extent = cfg.scatter.gaussian_smoothing_sigma .* ...
    cfg.scatter.gaussian_truncation_sigma;
far_background = x_cpu < -cfg.effective_width/2 - smoothing_extent | ...
    x_cpu > cfg.effective_width/2 + smoothing_extent;
scatter_phase_factor(:, far_background) = complex(1, 0);
runtime.scatter_phase_factor = to_device(scatter_phase_factor, ...
    precision, use_gpu);

thermal_basis = build_thermal_basis(x_cpu, cfg);
runtime.thermal_basis = to_device(thermal_basis, precision, use_gpu);

[mode_fields, longitudinal_wavenumber, mode_index, ...
    transverse_wavenumber, effective_mode_width] = ...
    build_hard_boundary_modes(x_cpu, ...
    cfg.simulation_width, cfg.wavelength, cfg.slab_effective_index, ...
    cfg.cladding_refractive_index, precision);
runtime.propagation.mode_fields = to_device(mode_fields, precision, use_gpu);
runtime.propagation.dx = to_device(dx, precision, use_gpu);
runtime.propagation.mode_index = mode_index;
runtime.propagation.transverse_wavenumber = transverse_wavenumber;
runtime.propagation.longitudinal_wavenumber = longitudinal_wavenumber;
runtime.propagation.effective_mode_width = effective_mode_width;
runtime.propagation.num_modes = numel(mode_index);

distances = [cfg.input.distance_to_first_scatter, ...
    cfg.scatter.layer_spacing, cfg.scatter.distance_to_thermal, ...
    cfg.thermal.column_spacing, cfg.thermal.distance_to_output];
[unique_distances, ~, distance_map] = unique(distances, 'stable');

runtime.propagation.modal_phase_factors = cell(1, numel(unique_distances));
for index = 1:numel(unique_distances)
    modal_phase_factor = build_modal_propagation_operator( ...
        longitudinal_wavenumber, unique_distances(index));
    runtime.propagation.modal_phase_factors{index} = to_device( ...
        modal_phase_factor, precision, use_gpu);
end
runtime.propagation.input_to_scatter = distance_map(1);
runtime.propagation.scatter_spacing = distance_map(2);
runtime.propagation.scatter_to_thermal = distance_map(3);
runtime.propagation.thermal_spacing = distance_map(4);
runtime.propagation.thermal_to_output = distance_map(5);

[sample_indices, ~, block_sum_weights, ...
    fundamental_mode_overlap_weights, port_edges, fundamental_modes] = ...
    build_output_mode_analyzer( ...
    x_cpu, cfg.effective_width, cfg.output.num_ports, dx);
runtime.output.sample_indices = sample_indices;
runtime.output.block_sum_weights = to_device(block_sum_weights, ...
    precision, use_gpu);
runtime.output.fundamental_mode_overlap_weights = to_device( ...
    fundamental_mode_overlap_weights, precision, use_gpu);
runtime.output.fundamental_modes = to_device(fundamental_modes, ...
    precision, use_gpu);
runtime.output.port_edges = port_edges;
runtime.output.class_port_indices = cfg.output.class_port_indices;
runtime.output.softmax_temperature = cfg.output.softmax_temperature;
end

function validate_config(cfg)
assert(~isempty(cfg.input.input_field_train), 'Call build_input_field first.');
assert(~isempty(cfg.input.input_field_test), 'Call build_input_field first.');
assert(~isempty(cfg.scatter.scatter_phase_profile), ...
    'Call build_scatter_phase first.');
assert(any(strcmpi(cfg.compute.precision, {'single', 'double'})), ...
    'cfg.compute.precision must be single or double.');
assert(strcmpi(cfg.propagation.boundary_condition, 'dirichlet'), ...
    'The boundary condition must be dirichlet.');
assert(isfield(cfg, 'slab_effective_index') && cfg.slab_effective_index > 0, ...
    'cfg.slab_effective_index must be a positive effective index.');
assert(isfield(cfg, 'cladding_refractive_index') && ...
    cfg.cladding_refractive_index >= 0 && ...
    cfg.cladding_refractive_index < cfg.slab_effective_index, ...
    ['cfg.cladding_refractive_index must be nonnegative and smaller than ' ...
    'cfg.slab_effective_index.']);
assert(cfg.simulation_width > cfg.effective_width, ...
    'simulation_width must exceed effective_width.');
assert(cfg.num_x >= 1 && cfg.num_x == floor(cfg.num_x), ...
    'cfg.num_x must be a positive integer.');
assert(size(cfg.input.input_field_train, 2) == cfg.num_x, ...
    'The training field sample count does not match cfg.num_x.');
assert(size(cfg.input.input_field_test, 2) == cfg.num_x, ...
    'The test field sample count does not match cfg.num_x.');
assert(size(cfg.scatter.scatter_phase_profile, 1) == cfg.scatter.num_layers, ...
    'The scatter-phase layer count does not match cfg.scatter.num_layers.');
assert(size(cfg.scatter.scatter_phase_profile, 2) == cfg.num_x, ...
    'The scatter-phase sample count does not match cfg.num_x.');
end

function [use_gpu, device_name] = select_compute_backend(compute)
use_gpu = false;
device_name = 'CPU';
if ~compute.use_gpu
    return;
end

try
    gpu_available = gpuDeviceCount > 0;
catch
    gpu_available = false;
end

if gpu_available
    try
        device = gpuDevice(compute.gpu_index);
        use_gpu = true;
        device_name = device.Name;
        return;
    catch exception
        if ~compute.allow_cpu_fallback
            rethrow(exception);
        end
        warning('OpticalChip:GPUInitializationFailed', ...
            'GPU initialization failed; falling back to CPU: %s', ...
            exception.message);
        return;
    end
end

if ~compute.allow_cpu_fallback
    error(['No MATLAB-compatible GPU was detected. A supported CUDA NVIDIA ' ...
        'GPU and Parallel Computing Toolbox are required.']);
end
warning('No MATLAB-compatible GPU was detected; falling back to CPU.');
end

function output = to_device(input, precision, use_gpu)
output = cast(input, precision);
if use_gpu
    output = gpuArray(output);
end
end

function basis = build_thermal_basis(x, cfg)
num_rows = cfg.thermal.num_rows;
electrode_width = cfg.effective_width / num_rows;
centers = -cfg.effective_width/2 + electrode_width/2 + ...
    (0:num_rows-1) * electrode_width;
basis = zeros(num_rows, numel(x), cfg.compute.precision);
for row = 1:num_rows
    basis(row, :) = cast(exp(-0.5 .* ((x - centers(row)) ./ ...
        cfg.thermal.gaussian_sigma).^2), cfg.compute.precision);
end
end

function [sample_indices, integration_weights, block_sum_weights, ...
        mode_overlap_weights, port_edges, fundamental_modes] = ...
        build_output_mode_analyzer( ...
        x, effective_width, num_ports, dx)
% Treat each output block as a hard-wall single-mode waveguide. Its
% fundamental mode is one positive sine half-wave, zero at both block edges.
port_edges = linspace(-effective_width/2, effective_width/2, num_ports+1);
sample_indices = find(x >= port_edges(1) & x <= port_edges(end));
x_selected = x(sample_indices);
num_selected = numel(sample_indices);
integration_weights = zeros(num_selected, num_ports);
block_sum_weights = zeros(num_selected, num_ports);
fundamental_modes = zeros(num_selected, num_ports);

for port = 1:num_ports
    if port < num_ports
        mask = x_selected >= port_edges(port) & ...
            x_selected < port_edges(port+1);
    else
        mask = x_selected >= port_edges(port) & ...
            x_selected <= port_edges(port+1);
    end
    local_indices = find(mask);
    if numel(local_indices) >= 2
        % Unit weights sum pointwise intensity over the complete block:
        % sum(abs(E_i).^2). No dx factor is applied to this measurement.
        block_sum_weights(local_indices, port) = 1;

        local_weights = dx .* ones(numel(local_indices), 1);
        local_weights([1, end]) = 0.5 * dx;
        integration_weights(local_indices, port) = local_weights;

        port_width = port_edges(port+1) - port_edges(port);
        local_mode = sin(pi .* (x_selected(local_indices) - ...
            port_edges(port)) ./ port_width).';
        discrete_norm = sqrt(sum(abs(local_mode).^2 .* local_weights));
        assert(discrete_norm > 0, ...
            'An output block has insufficient samples for its fundamental mode.');
        fundamental_modes(local_indices, port) = local_mode ./ discrete_norm;
    end
end

% Multiplication by this matrix evaluates integral(E*conj(phi_0) dx) for
% every output port. The modes are real here, but conj keeps the definition
% correct if complex output modes are introduced later.
mode_overlap_weights = conj(fundamental_modes) .* integration_weights;
end
