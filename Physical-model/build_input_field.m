function [field_train, field_test, data, cfg] = build_input_field(x, cfg)
%BUILD_INPUT_FIELD Build batched input fields from equally spaced Gaussians.

num_waveguides = cfg.input.num_waveguides;
channel_width = cfg.effective_width / num_waveguides;
centers = -cfg.effective_width/2 + channel_width/2 + ...
    (0:num_waveguides-1) * channel_width;

[data_x_train, data_y_train, data_x_test, data_y_test] = loadData();

data_x_train = cast(data_x_train, cfg.compute.precision);
field_train = complex(zeros(size(data_x_train, 1), numel(x), ...
    cfg.compute.precision));
for waveguide = 1:num_waveguides
    gaussian_envelope = cast(exp(-((x - centers(waveguide)) ./ ...
        cfg.input.gaussian_waist).^2), cfg.compute.precision);
    field_train = field_train + data_x_train(:, waveguide) .* gaussian_envelope;
end

data_x_test = cast(data_x_test, cfg.compute.precision);
field_test = complex(zeros(size(data_x_test, 1), numel(x), ...
    cfg.compute.precision));
for waveguide = 1:num_waveguides
    gaussian_envelope = cast(exp(-((x - centers(waveguide)) ./ ...
        cfg.input.gaussian_waist).^2), cfg.compute.precision);
    field_test = field_test + data_x_test(:, waveguide) .* gaussian_envelope;
end

data.data_x_train = data_x_train;
data.data_y_train = data_y_train;
data.data_x_test = data_x_test;
data.data_y_test = data_y_test;
data.centers = centers(:);
end
