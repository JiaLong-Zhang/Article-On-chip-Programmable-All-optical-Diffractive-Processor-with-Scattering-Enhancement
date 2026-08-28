function [data_x_train, data_y_train,data_x_test,data_y_test] = select_and_preprocess_dataset(labels_to_use, batch_size_train, batch_size_test)


dataset = load('MNIST.mat');
train_image_label = dataset.train_label;
train_image_mnist = dataset.train;
test_image_label = dataset.test_label;
test_image_mnist = dataset.test;

% batch_size_train = 200;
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

data_x_train = (zeros(64,batch_size_train));
for sample = 1:batch_size_train
    image = (train_image_mnist(:, :, 1,sample_indices(sample)));
    image = double(image);
    image = imresize(image, [8, 8], 'bilinear');
    image = double(reshape(image, 1, []));
    maximum = max(image, [], 'all');
    if maximum > 0
        image = image ./ maximum;
    end
    data_x_train(:, sample) = image;
end

% batch_size_test = 160;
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

data_x_test = (zeros(64, batch_size_test));
for sample = 1:batch_size_test
    image = (test_image_mnist(:, :, sample_indices(sample)));
    image = double(image);
    image = imresize(image, [8, 8], 'bilinear');
    image = double(reshape(image, 1, []));
    maximum = max(image, [], 'all');
    if maximum > 0
        image = image ./ maximum;
    end
    data_x_test(:,sample) = image;
end
