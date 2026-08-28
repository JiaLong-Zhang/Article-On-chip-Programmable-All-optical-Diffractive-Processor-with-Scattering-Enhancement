function modal_phase_factor = build_modal_propagation_operator( ...
    longitudinal_wavenumber, distance)
%BUILD_MODAL_PROPAGATION_OPERATOR Build propagating-mode phase factors.

if distance == 0
    modal_phase_factor = [];
    return;
end
assert(distance > 0, 'Propagation distance must be nonnegative.');
assert(isvector(longitudinal_wavenumber) && ...
    ~isempty(longitudinal_wavenumber), ...
    'At least one propagating mode is required.');
assert(isreal(longitudinal_wavenumber) && ...
    all(longitudinal_wavenumber >= 0), ...
    'Only real, nonnegative propagation constants are accepted.');

modal_phase_factor = exp(1i .* longitudinal_wavenumber .* distance);
end
