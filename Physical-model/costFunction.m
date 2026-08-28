function [cost, acc] = costFunction(results, class_port_indices, temperature)
%COSTFUNCTION Compute loss from perturbed fundamental-mode energy.

if isa(results.output_perturbed_fundamental_energy, 'gpuArray')
    port_energy = gather(results.output_perturbed_fundamental_energy);
else
    port_energy = results.output_perturbed_fundamental_energy;
end
labels = double(results.data_y(:).');
logits = port_energy(:, class_port_indices).' ./ temperature;
logits = softmax(logits);

cost = 0;
for index = 1:size(logits, 2)
    cost = cost - log(logits(labels(index), index));
end
cost = cost / size(logits, 2);
[~, prediction] = max(logits);
acc = nnz(prediction == labels) / size(logits, 2);
end
