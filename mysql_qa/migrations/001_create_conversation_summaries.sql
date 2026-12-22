-- Apply once to the configured MySQL database before enabling conversation summaries.
CREATE TABLE IF NOT EXISTS conversation_summaries (
    session_id VARCHAR(128) NOT NULL,
    summary_text VARCHAR(2000) NOT NULL DEFAULT '',
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (session_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
