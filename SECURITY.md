# Secrets

This project does not include any real password or API key.

- Put real values only in environment variables (see `.env.example`), in a local `.env` file, or in the app's own encrypted store on your machine.
- Never commit `.env`, `*.key`, encrypted key files, or runtime data. They are listed in `.gitignore`.
- Every key-like value in the test code is fake. It starts with `fake-` and cannot sign in or call any service.

If you find a real secret here by mistake, tell the maintainer at once.
