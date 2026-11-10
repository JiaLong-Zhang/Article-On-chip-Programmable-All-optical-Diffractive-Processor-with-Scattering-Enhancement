function cfg = default_config()
%DEFAULT_CONFIG Parameters for the hard-wall modal optical-chip simulation.
% All lengths use SI units (m), and all phases use radians.

um = 1e-6;

%% Compute backend
cfg.compute.use_gpu = true;              % Enable GPU acceleration when available
cfg.compute.allow_cpu_fallback = true;   % Fall back to CPU if no GPU is available
cfg.compute.gpu_index = 1;               % GPU device index
cfg.compute.precision = 'single';        % Use single on GPU; use double for validation

%% Global parameters
cfg.random_seed = 20260807;
cfg.wavelength = 1.55 * um;
cfg.slab_effective_index = 2.8478;        % Match the reference propagation model at 1.55 um
cfg.cladding_refractive_index = 1.44;     % Index used by the reference width correction
cfg.effective_width = 336 * um;
cfg.simulation_width = 340 * um;         % Physical width between the two hard walls

% Only interior points are stored; both omitted boundary samples have E = 0.
cfg.num_x = 4096*2 - 1;

%% Hard-wall modal propagation
cfg.propagation.boundary_condition = 'dirichlet';

%% Input waveguides
cfg.input.num_waveguides = 64;
cfg.input.gaussian_waist = 0.4 * um;
cfg.input.input_field_train = [];
cfg.input.input_field_test = [];
cfg.input.distance_to_first_scatter = 5 * um;

%% Random scattering region
cfg.scatter.enable = true;
cfg.scatter.num_layers = 3;
cfg.scatter.period = 0.5 * um;
cfg.scatter.delta_phase_max = pi;
cfg.scatter.gaussian_smoothing_sigma = 0.07 * um;
cfg.scatter.gaussian_truncation_sigma = 4;
cfg.scatter.layer_spacing = 100 * um;
cfg.scatter.distance_to_thermal = 100 * um;
cfg.scatter.scatter_phase_profile = [];

%% Thermal modulation region
cfg.thermal.num_rows = 8;
cfg.thermal.num_columns = 1;
cfg.thermal.column_spacing = 250 * um;
cfg.thermal.distance_to_output = 250 * um;
cfg.thermal.gaussian_sigma = 5.0 * um;
cfg.thermal.power_range = [0, 1];
cfg.thermal.max_phase = 2*pi;

%% Output layer
cfg.output.num_ports = 8;
cfg.output.class_port_indices = [3:6];
cfg.output.softmax_temperature = 1e-9;

%% Training parameters
cfg.training.iterations = 1000;
cfg.training.perturbation_scale = 0.008;
cfg.training.learning_rate = 0.01;
cfg.training.beta1 = 0.9;
cfg.training.beta2 = 0.999;
cfg.training.epsilon = 1e-8;
cfg.training.display_interval = 1;

cfg.test.test_interval = 5;
cfg.repeatnum = 10;

%% Output saving
cfg.save_results = true;
cfg.output_directory = fullfile(fileparts(mfilename('fullpath')), 'results_gpu');
cfg.file_name = sprintf('%d_%d_MNIST_four_hard_boundary', ...
    cfg.thermal.num_rows, cfg.thermal.num_columns);
end
