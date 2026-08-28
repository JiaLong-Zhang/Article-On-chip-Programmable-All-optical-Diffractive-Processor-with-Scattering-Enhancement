clear;
clc;

%% 
label = [0 1 5 8];       
batch_size_train = 200;     
batch_size_test = 160;      
randomSeed = 2026;             

%%
[data_x_train_origin, data_y_train_origin, data_x_test_origin, data_y_test_origin]...
    = select_and_preprocess_dataset(label, batch_size_train, batch_size_test);

data_x_train_origin = repelem(data_x_train_origin, 4,1);
data_x_test_origin = repelem(data_x_test_origin, 4,1);

%% 
scriptDirectory = fileparts(mfilename('fullpath'));

iteration_num = 10000;
test_interval = 5;
test_iteration_num = floor(iteration_num/test_interval);

repeatNum = 10;

acc_iteration_noscatter = zeros(repeatNum,iteration_num,1);
cost_iteration_noscatter =  zeros(repeatNum,iteration_num,1);

acc_iteration_noscatter_test = zeros(repeatNum,test_iteration_num,1);
cost_iteration_noscatter_test = zeros(repeatNum,test_iteration_num,1);

acc_iteration_scatter =  zeros(repeatNum,iteration_num,1);
cost_iteration_scatter =  zeros(repeatNum,iteration_num,1);

acc_iteration_scatter_test = zeros(repeatNum,test_iteration_num,1);
cost_iteration_scatter_test = zeros(repeatNum,test_iteration_num,1);

%%
%
for i = 1:1
    for j = 1:repeatNum
        data_x_train = data_x_train_origin;
        data_y_train = data_y_train_origin;
        data_x_test = data_x_test_origin;
        data_y_test = data_y_test_origin;

        freedomNum = 79;
        mask = generateRandomMask(length(label), size(data_x_train,1),freedomNum);
        T0 = rand(length(label), size(data_x_train,1));
        T = T0;
        v0 = 0;
        s0 = 0;
        acc = [];
        cost0 = [];
        cost1 = [];
        acc_test = [];
        cost_test = [];
        %% 并行随机梯度
        for epoch = 1:iteration_num

            deta_t = (rand(size(T))*2-1) * 0.03.*mask;

            alpha_v = 0.04 + exp(-epoch*2/iteration_num)*0.02;

            [cost0(epoch), acc(epoch)] =costFunction(data_x_train, data_y_train,T+deta_t); 
            [cost1(epoch), ~] = costFunction(data_x_train, data_y_train,T-deta_t);

            dt = 2 *deta_t* (cost0(end) - cost1(end));
            vt_t = 0.9*v0 + 0.1*dt;
            st_t = 0.999*s0 + 0.001*abs(dt).^2;
            Vt_t = vt_t/(1-0.9^epoch);
            St_t = st_t/(1-0.999^epoch);
            T = T - alpha_v*Vt_t./(sqrt(St_t) + 1e-8 );    
            v0 = vt_t;
            s0 = st_t;      

            if mod(epoch,test_interval) == 0
                test_index = epoch/test_interval;
                [cost_test(test_index), acc_test(test_index)] = costFunction(data_x_test, data_y_test,T);
                fprintf('Epoch %d | CF: %d | Train acc:%d | Test acc:%d\n', epoch, (cost0(epoch)+cost1(epoch))/2, acc(epoch),  acc_test(test_index));
            else
                fprintf('Epoch %d | CF: %d | Train acc:%d \n', epoch, (cost0(epoch)+cost1(epoch))/2, acc(epoch));
            end

            
        end
        %%
        acc_iteration_noscatter(j,:,i) = acc;
        cost_iteration_noscatter(j,:,i) = (cost0+cost1)/2;
        acc_iteration_noscatter_test(j,:,i) = acc_test;
        cost_iteration_noscatter_test(j,:,i) = cost_test;

        %%
        U = generateRandomRotation(size(data_x_train_origin,1));
        data_x_train = U*data_x_train_origin;
        data_x_test = U*data_x_test_origin;
        T = T0;
        v0 = 0;
        s0 = 0;
        acc = [];
        cost0 = [];
        cost1 = [];
        acc_test = [];
        cost_test = [];
        %% 并行随机梯度
        for epoch = 1:iteration_num

            deta_t = (rand(size(T))*2-1) * 0.03.*mask;

            alpha_v = 0.03 + exp(-epoch*2/iteration_num)*0.02;

            [cost0(epoch), acc(epoch)] =costFunction(data_x_train, data_y_train,T+deta_t); 
            [cost1(epoch), ~] = costFunction(data_x_train, data_y_train,T-deta_t);

            dt = 2 *deta_t* (cost0(end) - cost1(end));
            vt_t = 0.9*v0 + 0.1*dt;
            st_t = 0.999*s0 + 0.001*abs(dt).^2;
            Vt_t = vt_t/(1-0.9^epoch);
            St_t = st_t/(1-0.999^epoch);
            T = T - alpha_v*Vt_t./(sqrt(St_t) + 1e-8 );    
            v0 = vt_t;
            s0 = st_t;      

            if mod(epoch,test_interval) == 0
                test_index = epoch/test_interval;
                [cost_test(test_index), acc_test(test_index)] = costFunction(data_x_test, data_y_test,T);
                fprintf('Epoch %d | CF: %d | Train acc:%d | Test acc:%d\n', epoch, (cost0(epoch)+cost1(epoch))/2, acc(epoch),  acc_test(test_index));
            else
                fprintf('Epoch %d | CF: %d | Train acc:%d \n', epoch, (cost0(epoch)+cost1(epoch))/2, acc(epoch));
            end
        end
        %%
        acc_iteration_scatter(j,:,i) = acc;
        cost_iteration_scatter(j,:,i) = (cost0+cost1)/2;
        acc_iteration_scatter_test(j,:,i) = acc_test;
        cost_iteration_scatter_test(j,:,i) = cost_test;

        figure(1)
        plot(1:test_iteration_num, acc_iteration_noscatter_test(j,:,i));
        hold on
        plot(1:test_iteration_num, acc_iteration_scatter_test(j,:,i));
        hold off;

        figure(2)
        plot(1:test_iteration_num,cost_iteration_noscatter_test(j,:,i));
        hold on
        plot(1:test_iteration_num,cost_iteration_scatter_test(j,:,i));
        hold off;

    end
end
