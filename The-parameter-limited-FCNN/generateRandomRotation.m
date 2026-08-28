function O = generateRandomRotation(n)
    % GENERATERANDOMROTATION 生成一个 n*n 的随机旋转矩阵 (SO(n))
    % 输入: n - 矩阵的维度
    % 输出: O - 满足实数域 Haar 测度均匀分布的旋转矩阵 (行列式为 1)
    
    % 1. 生成实数标准正态分布矩阵
    Z = randn(n, n); 
    
    % 2. 进行 QR 分解
    [Q, R] = qr(Z); 
    
    % 3. 符号修正 (实数域的 Haar 测度要求)
    % 提取 R 的对角线元素的符号
    D = diag(R);
    S = sign(D);
    % 防止极小概率下对角线元素为 0 的情况
    S(S == 0) = 1; 
    
    % 4. 修正 Q 矩阵得到标准的正交矩阵 (O(n))
    O = Q * diag(S);
    
    % 5. 纯旋转修正 (将其限制在 SO(n) 群)
    % 检查行列式，如果为 -1 (包含镜像翻转)，则反转最后一列的符号
    if det(O) < 0
        O(:, end) = -O(:, end);
    end
end