# Fix all syntax errors in prediction_service.py
with open('src/prediction_service.py', 'r') as f:
    lines = f.readlines()

# Fix line 232 (index 231) - logger.info should have 24 spaces to match try block
lines[231] = '                        logger.info(f"Loaded conformal predictor for {symbol} {horizon_name}")\n'

# Fix line 336 (index 335) - features_scaled should have proper indentation after try
lines[335] = '                features_scaled = pd.DataFrame(\n'

# Write back
with open('src/prediction_service.py', 'w') as f:
    f.writelines(lines)

print('Fixed all syntax errors')
