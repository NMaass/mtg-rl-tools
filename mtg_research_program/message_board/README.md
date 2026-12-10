# Shared knowledge board

This is a portable file-based board. Sharing the kit in a repository or shared team folder allows researchers to exchange append-only posts. The HTML is an offline reading view, not a live hosted chat service.

## Post a finding

Copy templates/message.json into message_board/posts/ using a unique filename. Fill its task, author, type, claim, evidence, uncertainty, consequence and requested decision. Use one file per message to avoid concurrent writes. Link exact artifact versions or hashes when claiming a local result.

Do not edit an already-consumed finding silently. Add a correction with supersedes pointing to the original ID. Use reply_to for questions and reviews. The coordinator records accepted conclusions in DECISIONS.md and sends relevant updates to downstream task owners.

## Evidence categories

- source_reported: an inspected source reports it; the team has not reproduced it.
- locally_reproduced: this team has the artifact and run record.
- inference: conclusion from stated facts and assumptions.
- hypothesis: proposed method or explanation to test.

Message types: question, finding, blocker, review, decision, status. A source-reported result must not become locally reproduced just because two researchers repeat it.

## Refresh the view

Run python scripts/refresh_board.py from the extracted kit. It reads task_board.json and message_board/posts/*.json and rebuilds BOARD.html. It does not upload, contact anyone, execute training or change source task/post records. The generated task Markdown/CSV can be re-exported by the same script.

The six seeded posts contain real research notes with source links or explicitly labeled inferences. They do not claim any local model evaluation. New experiment posts should use actual results, not template placeholder numbers.
