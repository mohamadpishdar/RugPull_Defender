// Compile one Solidity file with a pinned solc-js release and print the runtime bytecode of one contract.
// Usage: node solc_compile.js <alias> <file.sol> <main contract> <optimizer 0|1> [runs] [evmVersion]
// Prints "OK <contract> <hex>" or "ERR <first compiler error>".
// When the named contract is missing, the contract with the largest runtime bytecode is used.
const [, , alias, file, main, opt, runs, evm] = process.argv;
const solc = require('./node_modules/' + alias);
const fs = require('fs');
const input = {
  language: 'Solidity',
  sources: { 'c.sol': { content: fs.readFileSync(file, 'utf8') } },
  settings: {
    optimizer: { enabled: opt === '1', runs: +(runs || 200) },
    ...(evm ? { evmVersion: evm } : {}),
    outputSelection: { '*': { '*': ['evm.deployedBytecode.object'] } },
  },
};
const compile = solc.compileStandardWrapper || solc.compile;   // releases before 0.5 expose compileStandardWrapper
const output = JSON.parse(compile(JSON.stringify(input)));
const errors = (output.errors || []).filter((e) => e.severity === 'error');
if (errors.length) { console.log('ERR ' + errors[0].formattedMessage.split('\n')[0]); process.exit(0); }
const contracts = output.contracts['c.sol'];
const size = (n) => contracts[n].evm.deployedBytecode.object.length;
const name = main && contracts[main] ? main : Object.keys(contracts).sort((a, b) => size(b) - size(a))[0];
console.log('OK ' + name + ' ' + contracts[name].evm.deployedBytecode.object);
