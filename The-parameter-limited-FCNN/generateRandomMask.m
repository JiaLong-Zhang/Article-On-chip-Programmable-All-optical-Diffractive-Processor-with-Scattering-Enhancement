function Mask = generateRandomMask(num_out, num_in, num_retain)
    % GENERATERANDOMMASK 生成全局随机稀疏掩码
    % 在整个矩阵中随机保留精确数目的连接，其余全部断开(遮盖)。
    %
    % 输入:
    %   num_out    - 输出维度 (矩阵行数，例如 10)
    %   num_in     - 输入维度 (矩阵列数，例如 512)
    %   num_retain - 需要保留的连接(矩阵元素为1)的总个数
    % 输出:
    %   Mask       - [num_out x num_in] 的掩码矩阵
    
    total_elements = num_out * num_in;
    
    % 安全性检查
    if num_retain > total_elements
        error('保留的元素数量(%d)不能超过矩阵的总元素个数(%d)！', num_retain, total_elements);
    end
    
    % 1. 初始化全零矩阵
    Mask = zeros(num_out, num_in);
    
    % 2. 使用 randperm 生成指定数量的、不重复的随机线性索引
    % randperm 保证了绝对的随机性且不会选中同一个位置两次
    random_indices = randperm(total_elements, num_retain);
    
    % 3. 将选中的线性索引位置设为 1
    Mask(random_indices) = 1;
end