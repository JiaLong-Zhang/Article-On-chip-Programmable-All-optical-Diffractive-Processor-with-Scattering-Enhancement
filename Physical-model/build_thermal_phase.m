function phase_profile = build_thermal_phase( ...
    column_power, thermal_basis, max_phase)
%BUILD_THERMAL_PHASE Build one thermal-column phase from cached Gaussian bases.

column_power = column_power(:).';
phase_profile = (max_phase .* column_power) * thermal_basis;
end
