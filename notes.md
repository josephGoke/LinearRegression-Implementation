# Linear Regression - Core Mathematical Concepts

## 1. Problem Setup

**Goal:** Find a linear relationship between input features (x) and target (y)

**Hypothesis Function:**
```
h_θ(x) = θ₀ + θ₁x₁ + θ₂x₂ + ... + θₙxₙ = θᵀx
```

**Notation:**
- h_θ(x) = our prediction
- θ = weights/parameters [θ₀, θ₁, ..., θₙ]
- x = feature vector [1, x₁, x₂, ..., xₙ] (1 for bias term)
- θ₀ = bias/intercept term


## 2. Cost Function

**Purpose:** Measure prediction errors

**Formula:**
```
J(θ) = (1/2) × Σᵢ₌₁ᵐ (h_θ(x⁽ⁱ⁾) - y⁽ⁱ⁾)²
```

Where:
- m = number of training examples
- (x⁽ⁱ⁾, y⁽ⁱ⁾) = i-th training example
- 1/2 = simplifies derivative



## 3. Gradient Descent

**Goal:** Find θ that minimizes J(θ)
**Update Rule:**
```
θⱼ := θⱼ - α × (∂/∂θⱼ)J(θ)
```


### Stochastic Gradient Descent (SGD)
**Update Rule (one example at a time):**
```
θⱼ := θⱼ + α × (y⁽ⁱ⁾ - h_θ(x⁽ⁱ⁾)) × xⱼ⁽ⁱ⁾
```

**Key Points:**
- α = learning rate (how big steps we take)
- Choose α carefully: too big = overshoot, too small = slow

## 4. Normal Equation

**Direct Solution (no iterations needed):**
```
θ = (XᵀX)⁻¹Xᵀy
```

**When to use:**
- Features < 10,000: Normal Equation (fast, exact)
- Features > 10,000: Gradient Descent (scales better)



## 5. Evaluation Metrics

### Mean Squared Error (MSE)
```
MSE = (1/m) × Σᵢ₌₁ᵐ (y⁽ⁱ⁾ - ŷ⁽ⁱ⁾)²
```

### Root Mean Squared Error (RMSE)
```
RMSE = √(MSE)
```



**R² Interpretation:**
- 1.0 = Perfect predictions
- 0.0 = As good as predicting the mean
- < 0 = Worse than predicting the mean

## 6. Implementation Notes

### SGD Update in Code
```python
# For each training example:
error = y[i] - prediction[i]
theta_j = theta_j + learning_rate * error * x_j[i]
```

### Key Implementation Steps
1. Add bias term (appended column of 1s to X)
2. Scale features for faster convergence


---

## Summary

**Core Concepts:**
- Linear regression finds the best line: `h_θ(x) = θᵀx`
- Cost function measures prediction errors: `J(θ) = (1/2) × Σ(errors)²`
- Gradient descent minimizes cost by updating: `θ := θ - α∇J(θ)`


