function [cost,acc] = costFunction(data_x,data_y,T)
        
    out = T*data_x/10;
    out = out.* ((2*rand(size(out))-1)*0.02 + 1);
    out = softmax(out);
    
    cost = 0;
    acc = 0;
    for i = 1:size(out,2)       
        cost = -log(out(data_y(i), i)) + cost;

        [~, n] = max(out(:,i));
        if n == data_y(i)
            acc = acc + 1;
        end 
    end
    acc = acc/size(out, 2);
    cost = cost/size(out, 2);

end