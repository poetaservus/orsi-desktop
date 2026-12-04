# Website deployment

O.R.S.I. can preview and publish a static site over explicit FTPS from an authorized project folder. Use a test site first. Add the target in website deployment settings and use the exact host, port, remote directory, and optional HTTPS verification URL supplied by your hosting provider. Credentials are stored in the encrypted profile when saved. The [example profile](../config/website-deployment.example.json) uses reserved example domains and a credential reference.

Preview the exact file changes and confirm the destination before approving publication. The default profile requires an encrypted backup and disables deletion. Recovery is scoped to the stored deployment attempt. A failed transfer can leave a partly updated site. Review the receipt and remote state before retrying or rolling back. The integration uses explicit FTPS and relies on the target server's TLS compatibility and access policy. [Privacy and security](security-architecture.md).
