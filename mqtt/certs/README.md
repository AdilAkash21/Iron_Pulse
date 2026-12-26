# MQTT live certificates

Place the broker CA, certificate, and private key in this directory before starting `docker-compose.live.yml`:

- `ca.crt`
- `server.crt`
- `server.key`

The files are mounted read-only into Mosquitto. The backend also needs the CA at `/mosquitto/certs/ca.crt`; because Docker Compose mounts this directory into the backend container, the live override can use that path.

Use a certificate whose server DNS name/IP SAN matches the hostname used by gateways and the backend. Never commit private keys or use the repository for production secrets.
