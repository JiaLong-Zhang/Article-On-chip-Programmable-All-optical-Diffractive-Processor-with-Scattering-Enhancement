clear;
clc;
close all;
for i = 10
    % Run the same two principal cases as the original main program.
    base_cfg = default_config();
    base_cfg.thermal.num_columns = i;
    base_cfg.file_name = sprintf('%d_%d_MNIST_four_hard_boundary', ...
        base_cfg.thermal.num_rows, base_cfg.thermal.num_columns);
    
    cfg_with_scatter = base_cfg;
    comparison.with_scatter = run_training_case(cfg_with_scatter, 'withscatter');

    cfg_without_scatter = base_cfg;
    cfg_without_scatter.scatter.enable = false;
    % Preserve the original no-scatter comparison setting.
    cfg_without_scatter.output.softmax_temperature = 1e-8;
    comparison.without_scatter = run_training_case( ...
        cfg_without_scatter, 'withoutscatter');
end


function histories = run_training_case(cfg, case_suffix)
fprintf('\nStarting %s hard-boundary case...\n', case_suffix);
% This CPU seed controls construction of the static scattering realization.
% Both comparison cases start from the same state. The no-scatter case uses
% scatter.enable = false and therefore receives an identically zero profile.
rng(cfg.random_seed, 'twister');

dx = cfg.simulation_width / (cfg.num_x + 1);
x = -cfg.simulation_width/2 + (1:cfg.num_x) * dx;

scatter_phase_profile = zeros(cfg.scatter.num_layers, cfg.num_x, ...
    cfg.compute.precision);
for layer = 1:cfg.scatter.num_layers
    scatter_phase_profile(layer, :) = cast(build_scatter_phase(x, cfg), ...
        cfg.compute.precision);
end
cfg.scatter.scatter_phase_profile = scatter_phase_profile;

[field_train, field_test, data, cfg] = build_input_field(x, cfg);
cfg.input.input_field_train = field_train;
cfg.input.input_field_test = field_test;
cfg.data = data;

fprintf('Preparing hard-wall modal operators and compute backend...\n');
runtime = prepare_simulation(cfg);
fprintf(['Compute backend: %s; precision: %s; interior samples: %d; ' ...
    'retained modes: %d\n'], runtime.device_name, runtime.precision, ...
    cfg.num_x, runtime.propagation.num_modes);

clear field_train field_test scatter_phase_profile x data;

iteration_num = cfg.training.iterations;
num_test_records = floor(iteration_num / cfg.test.test_interval) + 1;
cost_plus_history = zeros(cfg.repeatnum, iteration_num);
cost_minus_history = zeros(cfg.repeatnum, iteration_num);
trainAccuracy_history = zeros(cfg.repeatnum, iteration_num);
testAccuracy_history = zeros(cfg.repeatnum, num_test_records);
repeat_seeds = cfg.random_seed + (0:cfg.repeatnum-1);

for repeat_index = 1:cfg.repeatnum
    % Repeats use different streams, while repeat r uses exactly the same
    % stream in the with-scatter and without-scatter comparison cases.
    repeat_seed = repeat_seeds(repeat_index);
    rng(repeat_seed, 'twister');
    T = cast((rand(cfg.thermal.num_rows, cfg.thermal.num_columns)*2-1)*0.1+0.5, ...
        runtime.precision);
    if runtime.use_gpu
        T = gpuArray(T);
        try
            % These GPU random numbers include training perturbations and the
            % output fluctuations generated with rand(..., 'like', gpuArray).
            parallel.gpu.rng(repeat_seed);
        catch
            warning(['Could not set the GPU random seed. Training can continue, ' ...
                'but paired GPU random sequences may not be reproducible.']);
        end
    end
    v0 = zeros(size(T), 'like', T);
    s0 = zeros(size(T), 'like', T);
    training_timer = tic;

    for epoch = 1:iteration_num
        perturbation = (rand(size(T), 'like', T) .* 2 - 1) .* ...
            cast(cfg.training.perturbation_scale, 'like', T);

        results_plus = simulate_optical_chip(runtime, T + perturbation, 1);
        [cost_plus, accuracy] = costFunction(results_plus, ...
            runtime.output.class_port_indices, ...
            runtime.output.softmax_temperature);

        results_minus = simulate_optical_chip(runtime, T - perturbation, 1);
        cost_minus = costFunction(results_minus, ...
            runtime.output.class_port_indices, ...
            runtime.output.softmax_temperature);

        gradient_scale = cast(2 * (cost_plus - cost_minus), 'like', T);
        gradient_estimate = perturbation .* gradient_scale;

        beta1 = cast(cfg.training.beta1, 'like', T);
        beta2 = cast(cfg.training.beta2, 'like', T);
        vt = beta1 .* v0 + (1 - beta1) .* gradient_estimate;
        st = beta2 .* s0 + (1 - beta2) .* abs(gradient_estimate).^2;
        corrected_v = vt ./ (1 - beta1.^epoch);
        corrected_s = st ./ (1 - beta2.^epoch);

        learning_rate = cast(cfg.training.learning_rate, 'like', T);
        epsilon = cast(cfg.training.epsilon, 'like', T);
        T = T - learning_rate .* corrected_v ./ ...
            (sqrt(corrected_s) + epsilon);
        v0 = vt;
        s0 = st;

        cost_plus_history(repeat_index, epoch) = cost_plus;
        cost_minus_history(repeat_index, epoch) = cost_minus;
        trainAccuracy_history(repeat_index, epoch) = accuracy;

        tested_this_epoch = mod(epoch, cfg.test.test_interval) == 0 || ...
            epoch == 1;
        if tested_this_epoch
            results = simulate_optical_chip(runtime, T, 0);
            [~, test_accuracy] = costFunction(results, ...
                runtime.output.class_port_indices, ...
                runtime.output.softmax_temperature);
            test_index = floor(epoch / cfg.test.test_interval) + 1;
            testAccuracy_history(repeat_index, test_index) = test_accuracy;
        end

        if mod(epoch, cfg.training.display_interval) == 0 || epoch == 1
            average_cost = 0.5 * (cost_plus + cost_minus);
            if tested_this_epoch
                fprintf(['Repeat %d/%d, epoch %d/%d, loss %.6g, ' ...
                    'train accuracy %.2f%%, test accuracy %.2f%%, ' ...
                    'elapsed %.1f s\n'], repeat_index, cfg.repeatnum, ...
                    epoch, iteration_num, average_cost, ...
                    100 * trainAccuracy_history(repeat_index, epoch), ...
                    100 * testAccuracy_history(repeat_index, test_index), ...
                    toc(training_timer));
            else
                fprintf(['Repeat %d/%d, epoch %d/%d, loss %.6g, ' ...
                    'train accuracy %.2f%%, elapsed %.1f s\n'], ...
                    repeat_index, cfg.repeatnum, epoch, iteration_num, ...
                    average_cost, ...
                    100 * trainAccuracy_history(repeat_index, epoch), ...
                    toc(training_timer));
            end
        end
    end
end

histories.cost_plus_history = cost_plus_history;
histories.cost_minus_history = cost_minus_history;
histories.trainAccuracy_history = trainAccuracy_history;
histories.testAccuracy_history = testAccuracy_history;
histories.repeat_seeds = repeat_seeds;

if cfg.save_results
    if ~isfolder(cfg.output_directory)
        mkdir(cfg.output_directory);
    end
    save(fullfile(cfg.output_directory, ...
        strcat(cfg.file_name, '_', case_suffix, '.mat')), ...
        'cost_plus_history', 'cost_minus_history', ...
        'testAccuracy_history', 'trainAccuracy_history', 'repeat_seeds');
end
end
