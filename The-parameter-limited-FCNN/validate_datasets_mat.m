function validate_datasets_mat()
%VALIDATE_DATASETS_MAT Validate structure, metadata, labels, and source samples.

baseDir = fileparts(mfilename('fullpath'));
specs = {
    'MNIST',        [28 28 1 60000], [28 28 1 10000], [0 9];
    'FashionMNIST', [28 28 1 60000], [28 28 1 10000], [0 9];
    'SVHN',         [32 32 3 73257], [32 32 3 26032], [0 9];
    'CIFAR-10',     [32 32 3 50000], [32 32 3 10000], [0 9];
    'STL-10',       [96 96 3 5000],  [96 96 3 8000],  [1 10]
};

for i = 1:size(specs, 1)
    verify_dataset(baseDir, specs{i, 1}, specs{i, 2}, specs{i, 3}, specs{i, 4});
end

if isfolder(fullfile(baseDir, '_downloads')) && isfolder(fullfile(baseDir, '_work'))
    verify_idx_samples(baseDir, 'MNIST');
    verify_idx_samples(baseDir, 'FashionMNIST');
    verify_svhn_samples(baseDir);
    verify_cifar_samples(baseDir);
    verify_stl_samples(baseDir);
    fprintf('VALIDATION PASSED: all five MAT files are readable and source-consistent.\n');
else
    fprintf('Source-sample checks skipped because temporary source files were cleaned up.\n');
    fprintf('VALIDATION PASSED: all five MAT files are readable with valid structure and labels.\n');
end
end

function verify_dataset(baseDir, name, trainSize, testSize, labelRange)
datasetPath = fullfile(baseDir, [name '.mat']);
info = whos('-file', datasetPath);
expectedNames = sort({'test', 'test_label', 'train', 'train_label'});
assert(numel(info) == 4 && isequal(sort({info.name}), expectedNames), ...
    '%s must contain exactly train, train_label, test, and test_label.', datasetPath);

verify_mat_variable(datasetPath, 'train', trainSize, 'uint8');
verify_mat_variable(datasetPath, 'test', testSize, 'uint8');
verify_mat_variable(datasetPath, 'train_label', [trainSize(4) 1], 'uint8');
verify_mat_variable(datasetPath, 'test_label', [testSize(4) 1], 'uint8');

labels = load(datasetPath, 'train_label', 'test_label');
trainLabels = labels.train_label;
testLabels = labels.test_label;
assert(min(trainLabels) == labelRange(1) && max(trainLabels) == labelRange(2));
assert(min(testLabels) == labelRange(1) && max(testLabels) == labelRange(2));
assert(numel(unique(trainLabels)) == 10 && numel(unique(testLabels)) == 10);

if strcmp(name, 'CIFAR-10')
    assert(all(accumarray(double(trainLabels) + 1, 1, [10 1]) == 5000));
    assert(all(accumarray(double(testLabels) + 1, 1, [10 1]) == 1000));
elseif strcmp(name, 'STL-10')
    assert(all(accumarray(double(trainLabels), 1, [10 1]) == 500));
    assert(all(accumarray(double(testLabels), 1, [10 1]) == 800));
end

fprintf('  %-12s structure/labels OK\n', name);
end

function verify_mat_variable(path, variableName, expectedSize, expectedClass)
info = whos('-file', path);
info = info(strcmp({info.name}, variableName));
assert(numel(info) == 1, 'Variable %s missing or duplicated in %s.', variableName, path);
assert(strcmp(info.class, expectedClass), 'Unexpected variable class in %s.', path);
assert(isequal(info.size, expectedSize), 'Unexpected variable size in %s.', path);
end

function verify_idx_samples(baseDir, name)
sourceDir = fullfile(baseDir, '_work', name);
outputPath = fullfile(baseDir, [name '.mat']);
trainPath = fullfile(sourceDir, 'train-images-idx3-ubyte');
testPath = fullfile(sourceDir, 't10k-images-idx3-ubyte');

assert(isequal(read_mat_image(outputPath, 'train', 1), read_idx_image(trainPath, 1)));
assert(isequal(read_mat_image(outputPath, 'train', 60000), read_idx_image(trainPath, 60000)));
assert(isequal(read_mat_image(outputPath, 'test', 1), read_idx_image(testPath, 1)));
assert(isequal(read_mat_image(outputPath, 'test', 10000), read_idx_image(testPath, 10000)));
fprintf('  %-12s source samples OK\n', name);
end

function image = read_idx_image(path, index)
fid = fopen(path, 'rb', 'ieee-be');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
magic = fread(fid, 1, 'uint32=>uint32');
count = fread(fid, 1, 'uint32=>double');
rows = fread(fid, 1, 'uint32=>double');
cols = fread(fid, 1, 'uint32=>double');
assert(magic == 2051 && index >= 1 && index <= count);
fseek(fid, 16 + (index - 1) * rows * cols, 'bof');
raw = fread(fid, rows * cols, '*uint8');
image = reshape(raw, cols, rows).';
clear cleanup;
end

function verify_svhn_samples(baseDir)
sourceDir = fullfile(baseDir, '_downloads', 'SVHN');
outputPath = fullfile(baseDir, 'SVHN.mat');
sourceTrain = load(fullfile(sourceDir, 'train_32x32.mat'), 'X', 'y');
sourceTest = load(fullfile(sourceDir, 'test_32x32.mat'), 'X', 'y');
assert(isequal(read_mat_image(outputPath, 'train', 1), sourceTrain.X(:, :, :, 1)));
assert(isequal(read_mat_image(outputPath, 'train', size(sourceTrain.X, 4)), sourceTrain.X(:, :, :, end)));
assert(isequal(read_mat_image(outputPath, 'test', 1), sourceTest.X(:, :, :, 1)));

savedTrainLabels = load(outputPath, 'train_label').train_label;
expectedLabels = uint8(sourceTrain.y);
expectedLabels(expectedLabels == 10) = 0;
assert(isequal(savedTrainLabels, expectedLabels));
fprintf('  %-12s source samples OK\n', 'SVHN');
end

function verify_cifar_samples(baseDir)
sourceDir = fullfile(baseDir, '_work', 'CIFAR-10', 'extracted', 'cifar-10-batches-mat');
outputPath = fullfile(baseDir, 'CIFAR-10.mat');
firstBatch = load(fullfile(sourceDir, 'data_batch_1.mat'), 'data', 'labels');
lastBatch = load(fullfile(sourceDir, 'data_batch_5.mat'), 'data', 'labels');
testBatch = load(fullfile(sourceDir, 'test_batch.mat'), 'data', 'labels');
assert(isequal(read_mat_image(outputPath, 'train', 1), cifar_row(firstBatch.data(1, :))));
assert(isequal(read_mat_image(outputPath, 'train', 50000), cifar_row(lastBatch.data(end, :))));
assert(isequal(read_mat_image(outputPath, 'test', 1), cifar_row(testBatch.data(1, :))));
fprintf('  %-12s source samples OK\n', 'CIFAR-10');
end

function image = cifar_row(row)
image = permute(reshape(uint8(row).', 32, 32, 3), [2 1 3]);
end

function verify_stl_samples(baseDir)
sourceDir = fullfile(baseDir, '_work', 'STL-10', 'extracted', 'stl10_binary');
outputPath = fullfile(baseDir, 'STL-10.mat');
trainPath = fullfile(sourceDir, 'train_X.bin');
testPath = fullfile(sourceDir, 'test_X.bin');
assert(isequal(read_mat_image(outputPath, 'train', 1), read_stl_image(trainPath, 1)));
assert(isequal(read_mat_image(outputPath, 'train', 5000), read_stl_image(trainPath, 5000)));
assert(isequal(read_mat_image(outputPath, 'test', 1), read_stl_image(testPath, 1)));
assert(isequal(read_mat_image(outputPath, 'test', 8000), read_stl_image(testPath, 8000)));
fprintf('  %-12s source samples OK\n', 'STL-10');
end

function image = read_stl_image(path, index)
imageBytes = 96 * 96 * 3;
fid = fopen(path, 'rb');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fseek(fid, (index - 1) * imageBytes, 'bof');
raw = fread(fid, imageBytes, '*uint8');
assert(numel(raw) == imageBytes);
image = reshape(raw, 96, 96, 3);
clear cleanup;
end

function value = read_mat_image(path, variableName, index)
m = matfile(path);
reference = substruct('.', variableName, '()', {':', ':', ':', index});
value = subsref(m, reference);
end
