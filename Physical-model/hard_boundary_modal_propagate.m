function [output_field, modal_coefficients] = hard_boundary_modal_propagate( ...
    input_field, mode_fields, dx, modal_phase_factor)
%HARD_BOUNDARY_MODAL_PROPAGATE Explicitly project, propagate, and reconstruct.
% input_field has size [batch, x], while mode_fields has size [x, mode].
% The overlap integral is a_m = integral(E*conj(phi_m) dx). The propagated
% field is reconstructed as sum_m a_m*exp(i*beta_m*d)*phi_m(x).

if isempty(modal_phase_factor)
    output_field = input_field;
    modal_coefficients = [];
    return;
end

assert(size(input_field, 2) == size(mode_fields, 1), ...
    'The field grid and modal-field grid do not match.');
assert(size(mode_fields, 2) == numel(modal_phase_factor), ...
    'The number of mode fields and propagation factors does not match.');

% Traditional discrete overlap integral for every sample and every mode.
modal_coefficients = (input_field * conj(mode_fields)) .* dx;
modal_coefficients = modal_coefficients .* modal_phase_factor;

% Sum each propagated coefficient times its corresponding transverse mode.
output_field = modal_coefficients * mode_fields.';
end
