# Fix indentation in prediction_service.py
with open('src/prediction_service.py', 'r') as f:
    lines = f.readlines()

# Fix the indentation for lines 232 and 233 (0-indexed: 231 and 232)
lines[231] = '                        logger.info(f"Loaded conformal predictor for {symbol} {horizon_name}")\n'
lines[232] = '                    except Exception as e:\n'

# Write back
with open('src/prediction_service.py', 'w') as f:
    f.writelines(lines)

print('Fixed indentation')
