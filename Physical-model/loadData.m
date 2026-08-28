function [data_x_train, data_y_train, data_x_test, data_y_test] = loadData()
%LOADDATA Load MNIST and create the original four-class phase batches.

code_directory = fileparts(mfilename('fullpath'));
candidate_files = {fullfile(code_directory, 'MNIST.mat'), ...
    fullfile(code_directory, '..', 'MNIST.mat')};
data_file = '';


for index = 1:numel(candidate_files)
    if isfile(candidate_files{index})
        data_file = candidate_files{index};
        break;
    end
end
assert(~isempty(data_file), ...
    'MNIST.mat was not found in the code directory or its parent directory.');
dataset = load(data_file);

labels_to_use = [0, 1, 5, 8];

train_image_label = dataset.train_image_label;
train_image_mnist = dataset.train_image_mnist;
test_image_label = dataset.test_image_label;
test_image_mnist = dataset.test_image_mnist;

batch_size_train = 200;
samples_per_class = batch_size_train / numel(labels_to_use);
sample_indices = zeros(1, batch_size_train);
data_y_train = zeros(1, batch_size_train);

offset = 0;
for class_index = 1:numel(labels_to_use)
    candidates = find(train_image_label == labels_to_use(class_index));
    destination = offset + (1:samples_per_class);
    sample_indices(destination) = candidates(1:samples_per_class);
    data_y_train(destination) = class_index;
    offset = offset + samples_per_class;
end

data_x_train = complex(zeros(batch_size_train, 64));
for sample = 1:batch_size_train
    image = train_image_mnist(:, :, sample_indices(sample));
    image = imresize(image, [8, 8], 'bilinear');
    image = double(reshape(image, 1, []));
    maximum = max(image, [], 'all');
    if maximum > 0
        image = image ./ maximum;
    end
    data_x_train(sample, :) = image;
end

batch_size_test = 160;
samples_per_class = batch_size_test / numel(labels_to_use);
sample_indices = zeros(1, batch_size_test);
data_y_test = zeros(1, batch_size_test);

offset = 0;
for class_index = 1:numel(labels_to_use)
    candidates = find(test_image_label == labels_to_use(class_index));
    destination = offset + (1:samples_per_class);
    sample_indices(destination) = candidates(1:samples_per_class);
    data_y_test(destination) = class_index;
    offset = offset + samples_per_class;
end

data_x_test = complex(zeros(batch_size_test, 64));
for sample = 1:batch_size_test
    image = test_image_mnist(:, :, sample_indices(sample));
    image = imresize(image, [8, 8], 'bilinear');
    image = double(reshape(image, 1, []));
    maximum = max(image, [], 'all');
    if maximum > 0
        image = image ./ maximum;
    end
    data_x_test(sample, :) = image;
end
end
