function results = simulate_optical_chip(runtime, thermal_power, mode)
%SIMULATE_OPTICAL_CHIP Run one hard-wall modal forward pass on CPU or GPU.

if mode
    field = runtime.input_field_train;
else
    field = runtime.input_field_test;
end
thermal_power = cast(thermal_power, 'like', field);
propagation = runtime.propagation;

field = propagate(field, propagation.input_to_scatter, propagation);

num_scatter_layers = size(runtime.scatter_phase_factor, 1);
for layer = 1:num_scatter_layers
    % The original thin etched-phase layer is unchanged.
    field = field .* runtime.scatter_phase_factor(layer, :);
    if layer < num_scatter_layers
        operator_index = propagation.scatter_spacing;
    else
        operator_index = propagation.scatter_to_thermal;
    end
    field = propagate(field, operator_index, propagation);
end

num_columns = size(thermal_power, 2);
for column = 1:num_columns
    % The original Gaussian thermal phase construction is unchanged.
    phase_profile = build_thermal_phase(thermal_power(:, column), ...
        runtime.thermal_basis, runtime.thermal_max_phase);
    field = field .* exp(1i .* phase_profile);

    if column < num_columns
        operator_index = propagation.thermal_spacing;
    else
        operator_index = propagation.thermal_to_output;
    end
    field = propagate(field, operator_index, propagation);
end

[fundamental_energy, block_intensity_sum, ...
    perturbed_fundamental_energy] = ...
    collect_output_energy(field, runtime.output);

if mode
    results.data_y = runtime.data_y_train;
else
    results.data_y = runtime.data_y_test;
end
results.output_fundamental_energy = fundamental_energy;
results.output_block_intensity_sum = block_intensity_sum;
results.output_perturbed_fundamental_energy = ...
    perturbed_fundamental_energy;
end

function field = propagate(field, operator_index, propagation)
modal_phase_factor = propagation.modal_phase_factors{operator_index};
field = hard_boundary_modal_propagate(field, propagation.mode_fields, ...
    propagation.dx, modal_phase_factor);
end
