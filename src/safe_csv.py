import csv
import logging

logger = logging.getLogger(__name__)

def safe_read_csv(path, expected_cols: int):
    """Read CSV with automatic padding/truncation to handle schema mismatches."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, [])
        
        # Handle header mismatch
        if len(header) != expected_cols:
            logger.warning(f"CSV header has {len(header)} cols, expected {expected_cols}")
            if len(header) < expected_cols:
                header = header + ["unknown"] * (expected_cols - len(header))
            else:
                header = header[:expected_cols]
        
        for line_num, line in enumerate(r, 2):
            if len(line) != expected_cols:
                # pad or truncate
                if len(line) < expected_cols:
                    line = line + [""] * (expected_cols - len(line))
                else:
                    line = line[:expected_cols]
            rows.append(line)
    
    return header, rows