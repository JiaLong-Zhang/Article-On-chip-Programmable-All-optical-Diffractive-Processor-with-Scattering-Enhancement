function [fundamental_energy, block_intensity_sum, ...
    perturbed_fundamental_energy] = collect_output_energy(field, output)
%COLLECT_OUTPUT_ENERGY Return three measurements for every output block.
% fundamental_energy is the sine-fundamental overlap coefficient magnitude
% squared. block_intensity_sum is sum(abs(E_i).^2) over the complete block,
% without dx. perturbed_fundamental_energy applies the configured legacy
% random output fluctuation (currently +/-2.5 percent) to fundamental_energy.

selected_field = field(:, output.sample_indices);
intensity = abs(selected_field).^2;
block_intensity_sum = intensity * output.block_sum_weights;

fundamental_amplitude = selected_field * ...
    output.fundamental_mode_overlap_weights;
fundamental_energy = abs(fundamental_amplitude).^2;

noise = (rand(size(fundamental_energy), 'like', fundamental_energy) .* ...
    2 - 1) .* 0.025 + 1;
perturbed_fundamental_energy = fundamental_energy .* noise;
end
